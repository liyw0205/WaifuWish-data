#!/usr/bin/env python3
"""WaifuWish 卡面批量生成器（多线程）。

从 data/pools/*.json 读取卡牌定义，拼接 data/prompt_style.json 的风格后缀，
并发调用 OpenAI 兼容的生图接口，把 PNG 落到 assets/cards/<系列>/ 下。

渠道配置只从 config/channel.env 或 WAIFU_IMAGE_* 环境变量读取，不写入代码库。

示例：
    python3 tools/gen_cards.py                      # 全量（跳过已生成）
    python3 tools/gen_cards.py --channel grok       # 指定渠道（读 config/channel.<名>.env）
    python3 tools/gen_cards.py --channel nai --series 西游 --limit 3
    python3 tools/gen_cards.py --workers 5 --force
    python3 tools/gen_cards.py --dry-run            # 只打印最终提示词
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import ssl
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "data" / "pools"
STYLE_PATH = ROOT / "data" / "prompt_style.json"
CONFIG_DIR = ROOT / "config"
CONFIG_PATH = CONFIG_DIR / "channel.env"
OUT_DIR = ROOT / "assets" / "cards_v2"
LEGACY_OUT_DIR = ROOT / "assets" / "cards"
SOURCE_DIR: Path | None = None
MANIFEST_PATH = ROOT / "out" / "manifest_v2.json"

PRINT_LOCK = threading.Lock()
CHANNEL_LOCK = threading.Lock()
CHANNEL_POOL: list[dict[str, str]] = []
CHANNEL_IDX = 0
CHANNEL_SEMS: dict[str, threading.Semaphore] = {}
CHANNEL_BY_NAME: dict[str, dict[str, str]] = {}
UNSAFE_CHARS = re.compile(r"[^\w一-鿿·]+")

# v3 姿势池：按角色 id 稳定取，避免千篇一律侧身站姿
POSE_POOL = [
    "dynamic three-quarter turn looking back over shoulder, wind-blown hair, one leg stepped forward",
    "mid-action leap with weapon raised, strong foreshortening, energetic diagonal composition",
    "seated on a high ledge one knee up, relaxed confident adult pose, camera slightly low angle",
    "kneeling on one knee ready for battle, weapon across body, intense eye contact",
    "walking toward camera with purposeful stride, cape or sleeves flowing behind",
    "leaning against a pillar or weapon, hip cocked, alluring adult stance",
    "crouching low ready pose, hand near ground, sharp gaze upward",
    "arms lightly crossed under bust, elegant contrapposto, head tilted",
    "running through scene with motion blur trails, hair and fabric streaming",
    "sitting sideways with long legs crossed, chin resting on hand, coy smile",
    "holding signature weapon overhead in victory pose, arched back, triumphant expression",
    "half-turn profile into face, one hand adjusting hair, intimate close framing",
    "spinning mid-dance with wide sleeve or skirt arc, dynamic spiral composition",
    "climbing or stepping up ruins, high leg pose, looking down at viewer",
    "back view with face turned to camera, long hair cascade, sensual spine curve",
    "lunging strike pose with weight forward, dramatic perspective, intense motion",
    "perched on a railing one leg dangling, playful adult glance, loose fabric in wind",
    "drawing a weapon from the hip, twisted torso, sharp eyes, dynamic weight shift",
    "kneeling sit seiza-like but adult, hands on thighs, looking up with alluring eyes",
    "mid-twirl after a slash, hair and skirt frozen mid-motion, three-quarter camera",
    "leaning forward hands on knees, teasing smile, adult proportions, low camera",
    "side-sit on stone with one knee raised, chin on knuckles, lazy confident vibe",
    "ascending steps, looking back, one hand on rail, long legs emphasized",
    "casting pose with one arm raised, other hand at waist, fabric floating, not T-pose",
]

def log(message: str) -> None:
    with PRINT_LOCK:
        print(message, flush=True)


def _parse_env_file(path: Path) -> dict[str, str]:
    config: dict[str, str] = {}
    if not path.exists():
        return config
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        config[key.strip()] = value.strip()
    return config


def resolve_channel_path(channel: str | None) -> Path:
    """渠道文件优先级：--channel 名 → config/channel.<名>.env；否则 channel.env。"""
    if channel:
        name = channel.strip().lower()
        path = CONFIG_DIR / f"channel.{name}.env"
        if not path.exists():
            raise SystemExit(
                f"渠道配置不存在：{path.relative_to(ROOT)}（可用 nai / grok，或自建 channel.<名>.env）"
            )
        return path
    return CONFIG_PATH


def load_config(channel: str | None = None) -> dict[str, str]:
    """读取渠道 env；WAIFU_IMAGE_* 环境变量最后覆盖。密钥只存本地，不入库。"""
    path = resolve_channel_path(channel)
    config = _parse_env_file(path)
    # 未显式 --channel 时，若 channel.env 写了 WAIFU_IMAGE_CHANNEL=xxx 且存在对应文件，则再叠一层该文件
    if channel is None:
        named = (config.get("WAIFU_IMAGE_CHANNEL") or "").strip().lower()
        if named:
            named_path = CONFIG_DIR / f"channel.{named}.env"
            if named_path.exists() and named_path != path:
                merged = _parse_env_file(named_path)
                merged.update(config)
                config = merged
    for key, value in os.environ.items():
        if key.startswith("WAIFU_IMAGE_") and value:
            config[key] = value

    missing = [k for k in ("WAIFU_IMAGE_BASE_URL", "WAIFU_IMAGE_API_KEY") if not config.get(k)]
    if missing:
        raise SystemExit(
            f"缺少渠道配置 {missing}；请配置 config/channel.env 或 config/channel.<名>.env"
        )
    config.setdefault("WAIFU_IMAGE_CHANNEL", channel or path.stem.replace("channel.", "") or "default")
    config.setdefault("WAIFU_IMAGE_MODEL", "nai-diffusion-4-5-full")
    config.setdefault("WAIFU_IMAGE_SIZE", "832x1216")
    config.setdefault("WAIFU_IMAGE_WORKERS", "5")
    config.setdefault("WAIFU_IMAGE_TIMEOUT", "240")
    config.setdefault("WAIFU_IMAGE_RETRIES", "3")
    config["WAIFU_IMAGE_BASE_URL"] = config["WAIFU_IMAGE_BASE_URL"].rstrip("/")
    config["_CONFIG_PATH"] = str(path.relative_to(ROOT))
    return config


def load_channel_pool(channels: list[str] | None, single: str | None = None) -> list[dict[str, str]]:
    """加载一个或多个渠道；多渠道时 generate_one 轮询 + 失败切换。"""
    names: list[str] = []
    if channels:
        for raw in channels:
            for part in str(raw).split(","):
                name = part.strip().lower()
                if name:
                    names.append(name)
    elif single:
        names = [single.strip().lower()]
    else:
        return [load_config(None)]
    # 去重保序
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return [load_config(name) for name in ordered]


def next_channel_config(preferred_index: int | None = None) -> dict[str, str]:
    """线程安全轮询渠道。preferred_index 用于按任务稳定偏好，失败时仍可再调 next。"""
    global CHANNEL_IDX
    with CHANNEL_LOCK:
        if not CHANNEL_POOL:
            raise RuntimeError("CHANNEL_POOL 为空")
        if preferred_index is not None:
            cfg = CHANNEL_POOL[preferred_index % len(CHANNEL_POOL)]
            CHANNEL_IDX = (preferred_index + 1) % len(CHANNEL_POOL)
            return cfg
        cfg = CHANNEL_POOL[CHANNEL_IDX % len(CHANNEL_POOL)]
        CHANNEL_IDX = (CHANNEL_IDX + 1) % len(CHANNEL_POOL)
        return cfg


def parse_channel_workers(specs: list[str] | None, pool: list[dict[str, str]]) -> dict[str, int]:
    """解析 grok=7 grok2=3；未写则每渠道 1。"""
    out: dict[str, int] = {}
    if specs:
        for raw in specs:
            for part in str(raw).replace(",", " ").split():
                if "=" not in part:
                    continue
                name, num = part.split("=", 1)
                out[name.strip().lower()] = max(1, int(num))
    if not out:
        for cfg in pool:
            out[str(cfg.get("WAIFU_IMAGE_CHANNEL", "default"))] = 1
    return out


def setup_channel_slots(pool: list[dict[str, str]], workers_map: dict[str, int]) -> list[str]:
    """按权重展开渠道槽（7 个 grok + 3 个 grok2），并建立每渠道信号量。"""
    global CHANNEL_SEMS, CHANNEL_BY_NAME
    CHANNEL_BY_NAME = {str(c.get("WAIFU_IMAGE_CHANNEL")): c for c in pool}
    CHANNEL_SEMS = {}
    slots: list[str] = []
    for name, n in workers_map.items():
        if name not in CHANNEL_BY_NAME:
            continue
        CHANNEL_SEMS[name] = threading.Semaphore(n)
        slots.extend([name] * n)
    if not slots:
        # 回退：池内各 1
        for cfg in pool:
            name = str(cfg.get("WAIFU_IMAGE_CHANNEL"))
            CHANNEL_SEMS[name] = threading.Semaphore(1)
            slots.append(name)
    return slots


def cfg_for_channel(name: str) -> dict[str, str]:
    if name in CHANNEL_BY_NAME:
        return CHANNEL_BY_NAME[name]
    return CHANNEL_POOL[0]


def is_grok_channel(channel: str | None) -> bool:
    name = (channel or "").strip().lower()
    return name.startswith("grok")


def load_pools(series_filter: list[str] | None) -> list[dict]:
    pools = []
    for path in sorted(POOL_DIR.glob("*.json")):
        pool = json.loads(path.read_text(encoding="utf-8"))
        if series_filter and pool["series"] not in series_filter and pool["series_id"] not in series_filter:
            continue
        pools.append(pool)
    if not pools:
        raise SystemExit(f"未匹配到卡池（目录 {POOL_DIR}，筛选 {series_filter}）")
    return pools


def build_prompt(card: dict, style: dict, channel: str | None = None) -> str:
    """人物按 vibe 叠大姐姐/邻家少女气质；modest 仍走 modest_suffix；grok 软化衣着。"""
    channel_name = (channel or "").strip().lower()
    grok = is_grok_channel(channel_name)
    extra = ""
    body = card["prompt"].strip().rstrip(",.")
    if card.get("dlc") or str(card.get("id") or "").startswith("DLC-"):
        # DLC 人设句已写全，禁止再叠 vibe/稀有度/类型套话和统一姿势
        if grok:
            body = soften_prompt_for_grok(body)
        return body
    if card["type"] == "人物":
        if card.get("modest"):
            extra = style.get("modest_suffix", "")
        elif card.get("r18"):
            extra = style.get("r18_suffix") or style.get("sensual_suffix", "")
            # R18 不走 grok 软化，否则尺度会被压成普通福利装
        elif card.get("allure_ref"):
            extra = style.get("sensual_suffix") or style.get("sensual_suffix_grok", "")
            # 官方立绘诱惑反差：保留薄衣词，不走 grok 软化
        else:
            vibe = (card.get("vibe") or "onee").strip().lower()
            if vibe in ("girl", "girl_next_door", "邻家", "少女"):
                key = "girl_suffix_grok" if grok else "girl_suffix"
                extra = style.get(key) or style.get("girl_suffix") or style.get("sensual_suffix_grok", "")
            else:
                if grok:
                    extra = style.get("sensual_suffix_grok") or style.get("sensual_suffix", "")
                else:
                    extra = style.get("sensual_suffix", "")
            if grok:
                body = soften_prompt_for_grok(body)
        # v3：按 id 稳定注入独立姿势，打破侧身站姿同质化
        if card.get("v3_pose") or card.get("unique_pose") or card.get("allure_ref"):
            pose = card.get("unique_pose") or pose_for_id(card["id"])
            body = f"{body}, UNIQUE POSE: {pose}"
    parts = [
        body,
        extra,
        style["rarity_flavor"].get(card["rarity"], ""),
        style["type_suffix"].get(card["type"], ""),
    ]
    return ", ".join(part.strip().strip(",") for part in parts if part.strip())


def pose_for_id(card_id: str) -> str:
    h = sum(ord(ch) for ch in card_id) + len(card_id) * 17
    return POSE_POOL[h % len(POSE_POOL)]


_V21_CACHE: dict | None = None
_V21_ASSIGN: dict | None = None
V21_SLOT = 0


def load_v21_mods() -> dict:
    global _V21_CACHE
    if _V21_CACHE is None:
        _V21_CACHE = json.loads((ROOT / "data" / "v21_mods.json").read_text(encoding="utf-8"))
    return _V21_CACHE


def load_v21_assign() -> dict:
    global _V21_ASSIGN
    if _V21_ASSIGN is None:
        path = ROOT / "data" / "v21_assignments.json"
        _V21_ASSIGN = json.loads(path.read_text(encoding="utf-8")).get("cards", {})
    return _V21_ASSIGN


def v21_for_card(card: dict, slot: int | None = None) -> tuple[str, str, str, str]:
    """返回 (服饰改法, 场景, 专属动作, 镜头)。动作来自人设，不走通用卖肉表。"""
    mods = load_v21_mods()
    assign = load_v21_assign().get(card["id"], {})
    cloth_map = {c["id"]: c["en"] for c in mods.get("clothing_mods") or []}
    cam_map = {c["id"]: c["en"] for c in mods.get("cameras") or []}
    cloth_id = assign.get("clothing") or "C_剪短"
    cam_id = assign.get("camera") or "K02_平视"
    pose = assign.get("pose_en") or (
        "standing in her own place, both feet planted, two arms two legs, one hand on her signature prop"
    )
    scene = assign.get("scene_en") or "her own recognizable v2 scene, body grounded"
    cloth = assign.get("clothing_en") or "keep her existing costume, edit only one named piece"
    return (
        cloth,
        scene,
        pose,
        cam_map.get(cam_id, "eye-level three-quarter camera"),
    )


_V22_ASSIGN: dict | None = None


def load_v22_assign() -> dict:
    global _V22_ASSIGN
    if _V22_ASSIGN is None:
        path = ROOT / "data" / "v22_assignments.json"
        _V22_ASSIGN = json.loads(path.read_text(encoding="utf-8")).get("cards", {}) if path.exists() else {}
    return _V22_ASSIGN


def v22_for_card(card: dict) -> str:
    a = load_v22_assign().get(card["id"], {})
    return a.get("clothing_en") or (
        f"{card.get('name')} character-colored dudou and matching sheer, midriff bare, "
        "not a generic white belly-band, two arms two legs"
    )


def soften_prompt_for_grok(text: str) -> str:
    """降低 grok 审核敏感衣着词，保留脸/动作/身份。"""
    replacements = [
        (r"\bsheer\b", "flowing"),
        (r"\btranslucent\b", "lightweight"),
        (r"\bgauze\b", "silk"),
        (r"\btiny dudou\b", "stylish bodice"),
        (r"\bdudou\b", "bodice"),
        (r"\bbare midriff\b", "fitted waist"),
        (r"\bexposed midriff and navel\b", "elegant waistline"),
        (r"\bbare back\b", "open-back design"),
        (r"\bbackless\b", "open-back"),
        (r"\bno outer robe\b", "streamlined silhouette"),
        (r"\bhigh hip slit skirt\b", "flowing high-slit skirt"),
        (r"\bbare shoulders and collarbone\b", "graceful neckline"),
        (r"\bbare legs\b", "long legs"),
        (r"\bunderbust armor\b", "light ornamental armor"),
        (r"\bunderbust\b", "fitted"),
        (r"\brevealing\b", "stylish"),
        (r"\bseductive\b", "alluring"),
        (r"\blingerie\b", "ornate underlayer"),
        (r"\bcompletely nude\b", "fully clothed"),
        (r"\btopless\b", "fully clothed"),
        (r"\bbarely covering the body\b", "draped elegantly over the figure"),
        (r"\bonly at the waist\b", "at the waist"),
        (r"\bonly top\b", "top"),
        (r"\brecline\b", "seated elegantly"),
        (r"\blanguidly\b", "gracefully"),
        (r"\bbedroom eyes\b", "soft half-lidded eyes"),
        (r"\blip bite\b", "subtle smile"),
    ]
    out = text
    for pat, rep in replacements:
        out = re.sub(pat, rep, out, flags=re.I)
    return out


def negative_for(card: dict, style: dict, channel: str | None = None) -> str:
    channel_name = (channel or "").strip().lower()
    if card.get("modest"):
        return style.get("negative_prompt_modest") or style.get("negative_prompt", "")
    if is_grok_channel(channel_name):
        base = style.get("negative_prompt_grok") or style.get("negative_prompt", "")
    else:
        base = style.get("negative_prompt", "")
    # v3 额外压同质化侧身站姿
    if card.get("v3_pose"):
        extra = (
            "same side profile standing pose, identical three-quarter stock pose, "
            "mirrored T-pose, stiff mannequin stance, repeated composition, watermark, text, logo"
        )
        return f"{base}, {extra}" if base else extra
    if card.get("v21_pose"):
        extra = (
            "extra arms, extra legs, third thigh, third foot, six fingers, fused fingers, "
            "missing limb, dislocated joints, broken anatomy, floating limb, "
            "two torsos, extra head, deformed hands, extra hips"
        )
        return f"{base}, {extra}" if base else extra
    return base


def set_out_dir(path: str | Path | None = None) -> Path:
    """切换输出目录；默认 assets/cards_v2（旧库 assets/cards 只读回退）。"""
    global OUT_DIR, MANIFEST_PATH
    if path:
        candidate = Path(path)
        OUT_DIR = candidate if candidate.is_absolute() else (ROOT / candidate)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # manifest 跟输出版本走
    tag = OUT_DIR.name.replace("cards_", "") if OUT_DIR.name.startswith("cards_") else OUT_DIR.name
    MANIFEST_PATH = ROOT / "out" / f"manifest_{tag}.json"
    return OUT_DIR


def set_source_dir(path: str | Path | None = None) -> Path | None:
    """图生图参考目录（如 v2 → v3）。"""
    global SOURCE_DIR
    if not path:
        SOURCE_DIR = None
        return None
    candidate = Path(path)
    SOURCE_DIR = candidate if candidate.is_absolute() else (ROOT / candidate)
    if not SOURCE_DIR.exists():
        raise SystemExit(f"source-dir 不存在: {SOURCE_DIR}")
    return SOURCE_DIR


def target_path(pool: dict, card: dict, root: Path | None = None) -> Path:
    name = UNSAFE_CHARS.sub("_", card["name"]).strip("_") or "card"
    base = root if root is not None else OUT_DIR
    return base / f"{pool['series_id']}_{pool['series']}" / f"{card['id']}_{name}.png"


def _ssl_context(config: dict[str, str] | None = None):
    """futureppo 等站证书主机名对不上时，渠道可设 WAIFU_IMAGE_SSL_VERIFY=0。"""
    flag = ""
    if config:
        flag = (config.get("WAIFU_IMAGE_SSL_VERIFY") or "").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return ssl._create_unverified_context()
    return None


def http_post_json(url: str, payload: dict, headers: dict, timeout: float, config: dict[str, str] | None = None) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    ctx = _ssl_context(config)
    with urllib.request.urlopen(request, timeout=timeout, context=ctx) as response:
        return json.loads(response.read().decode("utf-8"))


def http_get_bytes(url: str, timeout: float, config: dict[str, str] | None = None) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "WaifuWish/1.0"})
    ctx = _ssl_context(config)
    with urllib.request.urlopen(request, timeout=timeout, context=ctx) as response:
        return response.read()


def request_image(config: dict[str, str], prompt: str, negative_prompt: str) -> bytes:
    """调用 /v1/images/generations，统一返回 PNG 字节（兼容 JPEG/WebP）。"""
    payload = {
        "model": config["WAIFU_IMAGE_MODEL"],
        "prompt": prompt,
        "n": 1,
        "size": config["WAIFU_IMAGE_SIZE"],
        "response_format": "b64_json",
    }
    if negative_prompt:
        payload["negative_prompt"] = negative_prompt
    return _post_image_payload(config, "/v1/images/generations", payload)


def request_image_edit(
    config: dict[str, str],
    prompt: str,
    negative_prompt: str,
    source_png: bytes,
) -> bytes:
    """图生图：Grok 走 JSON data-url；gpt-image 走 multipart/form-data。"""
    ch = (config.get("WAIFU_IMAGE_CHANNEL") or "").lower()
    model = (config.get("WAIFU_IMAGE_MODEL") or "").lower()
    if ch == "gpt" or model.startswith("gpt-image") or (config.get("WAIFU_IMAGE_EDIT_STYLE") or "").lower() == "multipart":
        return _request_image_edit_multipart(config, prompt, source_png)
    ref = _shrink_ref_image(source_png, max_side=768)
    b64 = base64.b64encode(ref).decode("ascii")
    mime = "image/jpeg" if ref[:3] == b"\xff\xd8\xff" else "image/png"
    payload: dict = {
        "model": config["WAIFU_IMAGE_MODEL"],
        "prompt": prompt,
        "response_format": "b64_json",
        "aspect_ratio": "2:3",
        "images": [
            {
                "type": "image_url",
                "url": f"data:{mime};base64,{b64}",
            }
        ],
    }
    if negative_prompt:
        payload["negative_prompt"] = negative_prompt
    return _post_image_payload(config, "/v1/images/edits", payload)


def _request_image_edit_multipart(config: dict[str, str], prompt: str, source_png: bytes) -> bytes:
    import uuid

    ref = _shrink_ref_image(source_png, max_side=1024)
    boundary = uuid.uuid4().hex
    fields = {
        "model": config["WAIFU_IMAGE_MODEL"],
        "prompt": prompt,
        "n": "1",
        "size": config.get("WAIFU_IMAGE_SIZE") or "1024x1536",
    }
    parts: list[bytes] = []
    for key, val in fields.items():
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
                f"{val}\r\n"
            ).encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="ref.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(ref)
    parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    headers = {
        "Authorization": f"Bearer {config['WAIFU_IMAGE_API_KEY']}",
        "Accept": "application/json",
        "User-Agent": "WaifuWish/1.0",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    timeout = float(config["WAIFU_IMAGE_TIMEOUT"])
    request = urllib.request.Request(
        f"{config['WAIFU_IMAGE_BASE_URL']}/v1/images/edits",
        data=body,
        headers=headers,
        method="POST",
    )
    ctx = _ssl_context(config)
    with urllib.request.urlopen(request, timeout=timeout, context=ctx) as response:
        data = json.loads(response.read().decode("utf-8"))
    items = data.get("data") or []
    if not items:
        raise RuntimeError(f"接口未返回图片: {json.dumps(data, ensure_ascii=False)[:200]}")
    item = items[0]
    if item.get("b64_json"):
        raw = base64.b64decode(item["b64_json"])
    elif item.get("url"):
        raw = http_get_bytes(item["url"], timeout, config)
    else:
        raise RuntimeError(f"返回体缺少 b64_json / url 字段: {str(item)[:200]}")
    return ensure_png_bytes(raw)


def _shrink_ref_image(data: bytes, max_side: int = 768) -> bytes:
    """缩小参考图，避免 edits 超时/拒收过大 body。"""
    try:
        from io import BytesIO

        from PIL import Image
    except ImportError:
        return data
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except Exception:  # noqa: BLE001
        return data
    image = image.convert("RGB")
    w, h = image.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=88, optimize=True)
    return buf.getvalue()


def _post_image_payload(config: dict[str, str], endpoint: str, payload: dict) -> bytes:
    headers = {
        "Authorization": f"Bearer {config['WAIFU_IMAGE_API_KEY']}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "WaifuWish/1.0",
    }
    timeout = float(config["WAIFU_IMAGE_TIMEOUT"])
    data = http_post_json(
        f"{config['WAIFU_IMAGE_BASE_URL']}{endpoint}", payload, headers, timeout, config
    )
    items = data.get("data") or []
    if not items:
        raise RuntimeError(f"接口未返回图片: {json.dumps(data, ensure_ascii=False)[:200]}")
    item = items[0]
    if item.get("b64_json"):
        raw = base64.b64decode(item["b64_json"])
    elif item.get("url"):
        raw = http_get_bytes(item["url"], timeout, config)
    else:
        raise RuntimeError(f"返回体缺少 b64_json / url 字段: {str(item)[:200]}")
    return ensure_png_bytes(raw)


def describe_error(error: BaseException) -> str:
    if isinstance(error, urllib.error.HTTPError):
        try:
            detail = error.read().decode("utf-8", "replace")[:200]
        except Exception:  # noqa: BLE001 - 读取错误体失败时退回状态码
            detail = ""
        return f"HTTP {error.code} {detail}".strip()
    return f"{type(error).__name__}: {error}"


def png_size(data: bytes) -> tuple[int, int] | None:
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    return width, height


def ensure_png_bytes(data: bytes) -> bytes:
    """NAI 常回 PNG；Grok 等可能回 JPEG/WebP，统一转 PNG 再落盘。"""
    if png_size(data):
        return data
    try:
        from io import BytesIO

        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("返回非 PNG，且未安装 Pillow，无法转码") from exc
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except Exception as exc:  # noqa: BLE001
        kind = data[:4].hex() if data else "empty"
        raise RuntimeError(f"无法识别图片格式（magic={kind}, {len(data)} 字节）") from exc
    buf = BytesIO()
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    image.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def generate_one(job: dict, config: dict[str, str], counter: dict) -> dict:
    retries = int(config["WAIFU_IMAGE_RETRIES"])
    # 多渠道时多给几次机会，便于切换 host
    if len(CHANNEL_POOL) > 1:
        retries = max(retries, len(CHANNEL_POOL) * 2)
    path: Path = job["path"]
    last_error = ""
    source = None
    # 链式动画：运行时再解析 base_id（前一帧可能刚生成）
    source_path = job.get("source_path")
    if not source_path and job.get("base_id"):
        bp = find_card_path_by_id(str(job["base_id"]))
        if bp is not None and bp.exists() and bp.stat().st_size > 0:
            source_path = str(bp)
            job["source_path"] = source_path
    if source_path:
        sp = Path(source_path)
        if sp.exists() and sp.stat().st_size > 0:
            source = sp.read_bytes()
        elif job.get("base_id"):
            # 再试一次 base_id
            bp = find_card_path_by_id(str(job["base_id"]))
            if bp is not None and bp.exists():
                source = bp.read_bytes()
                job["source_path"] = str(bp)
    elif job.get("source_image"):
        source = job["source_image"]
    mode = "img2img" if source else "txt2img"
    names = list(CHANNEL_BY_NAME.keys()) or [str(config.get("WAIFU_IMAGE_CHANNEL", "default"))]
    pinned = job.get("channel_name") or names[0]
    for attempt in range(1, retries + 1):
        started = time.time()
        if attempt == 1:
            ch_name = pinned
        else:
            # 失败换渠道
            ch_name = names[(names.index(pinned) + attempt - 1) % len(names)] if pinned in names else names[0]
        cfg = cfg_for_channel(ch_name) if CHANNEL_BY_NAME else config
        ch_name = cfg.get("WAIFU_IMAGE_CHANNEL", ch_name)
        sem = CHANNEL_SEMS.get(ch_name)
        if sem:
            sem.acquire()
        try:
            if source:
                image = request_image_edit(
                    cfg, job["prompt"], job["negative_prompt"], source
                )
            else:
                image = request_image(cfg, job["prompt"], job["negative_prompt"])
            size = png_size(image)
            if not size:
                raise RuntimeError(f"转码后仍不是 PNG（{len(image)} 字节）")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".png.part")
            tmp.write_bytes(image)
            tmp.replace(path)
            with PRINT_LOCK:
                counter["done"] += 1
                index = counter["done"]
            log(
                f"[{index}/{counter['total']}] OK   {job['id']} {job['name']} "
                f"({mode}/{ch_name} {len(image) // 1024}KB {size[0]}x{size[1]} "
                f"{time.time() - started:.1f}s 第{attempt}次)"
            )
            return {
                **job_meta(job),
                "status": "ok",
                "bytes": len(image),
                "attempts": attempt,
                "wh": list(size),
                "mode": mode,
                "channel": ch_name,
            }
        except Exception as error:  # noqa: BLE001 - 单卡失败不应中断整批
            last_error = describe_error(error)
            log(
                f"      重试 {job['id']} {job['name']} 第{attempt}/{retries}次 "
                f"[{ch_name}] 失败: {last_error}"
            )
            if attempt < retries:
                time.sleep(min(2 ** attempt, 8))
        finally:
            if sem:
                sem.release()
    with PRINT_LOCK:
        counter["done"] += 1
        counter["failed"] += 1
        index = counter["done"]
    log(f"[{index}/{counter['total']}] FAIL {job['id']} {job['name']} -> {last_error}")
    return {
        **job_meta(job),
        "status": "failed",
        "error": last_error,
        "attempts": retries,
        "mode": mode,
    }


def job_meta(job: dict) -> dict:
    meta = {
        "id": job["id"],
        "series": job["series"],
        "name": job["name"],
        "type": job["type"],
        "rarity": job["rarity"],
        "modest": bool(job.get("modest")),
        "file": str(job["path"].relative_to(ROOT)),
        "prompt": job["prompt"],
    }
    if job.get("festival"):
        meta["festival"] = job["festival"]
    if job.get("season"):
        meta["season"] = job["season"]
    if job.get("base_id"):
        meta["base_id"] = job["base_id"]
    if job.get("mode"):
        meta["mode"] = job["mode"]
    return meta


def find_card_path_by_id(card_id: str) -> Path | None:
    """在全部卡池中按 id 找原图路径（SOURCE_DIR → OUT_DIR → 旧库）。"""
    if not card_id:
        return None
    hit_unexist: Path | None = None
    roots: list[Path] = []
    if SOURCE_DIR is not None:
        roots.append(SOURCE_DIR)
    roots.extend([OUT_DIR, LEGACY_OUT_DIR])
    # 去重保序
    uniq: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        key = str(r.resolve()) if r.exists() else str(r)
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    for path in sorted(POOL_DIR.glob("*.json")):
        try:
            pool = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for card in pool.get("cards", []):
            if card.get("id") != card_id:
                continue
            for root in uniq:
                p = target_path(pool, card, root)
                if p.exists() and p.stat().st_size > 0:
                    return p
            hit_unexist = target_path(pool, card)
    return hit_unexist


def build_jobs(
    pools: list[dict],
    style: dict,
    limit: int | None,
    force: bool,
    channel: str | None = None,
    type_filter: list[str] | None = None,
    img2img: bool = False,
    ids: list[str] | None = None,
    v3_mode: bool = False,
    v21_mode: bool = False,
    v22_mode: bool = False,
    v23_mode: bool = False,
) -> tuple[list[dict], int]:
    """展开卡池为任务列表。

    - 普通卡：已存在且非 --force 则跳过
    - --img2img：参考图优先 SOURCE_DIR，再 OUT_DIR；输出写 OUT_DIR
    - 节日皮肤 card.base_id：优先用原卡图做服饰特化图生图
    - v3_mode：强制独立姿势 + 色气换装图生图前缀
    - v21_mode：从 v2 图生图，本命装色气剪裁 + 人设表情
    """
    jobs: list[dict] = []
    skipped = 0
    id_set = {x.strip() for x in ids} if ids else None
    type_set = set(type_filter) if type_filter else None
    job_i = 0
    for pool in pools:
        taken = 0
        for card in pool["cards"]:
            if type_set and card["type"] not in type_set:
                continue
            if id_set and card["id"] not in id_set and card["name"] not in id_set:
                continue
            if limit is not None and taken >= limit:
                break
            path = target_path(pool, card)
            taken += 1
            exists = path.exists() and path.stat().st_size > 0
            # 图生图参考：SOURCE_DIR > 当前 OUT 已有图
            source_candidate = None
            if SOURCE_DIR is not None:
                sp = target_path(pool, card, SOURCE_DIR)
                if sp.exists() and sp.stat().st_size > 0:
                    source_candidate = sp
            if source_candidate is None and exists:
                source_candidate = path

            base_id = card.get("base_id")
            base_path = find_card_path_by_id(base_id) if base_id else None
            # 官方立绘参考（避免猜图）
            ref_path = None
            raw_ref = card.get("ref_path")
            if raw_ref:
                rp = Path(raw_ref)
                if not rp.is_absolute():
                    rp = ROOT / rp
                if rp.exists() and rp.stat().st_size > 0:
                    ref_path = rp
            # 链式帧：即使前帧尚未落盘，也按图生图任务处理（运行时再解析）
            use_skin_i2i = bool(
                ref_path
                or (
                    base_id
                    and (
                        card.get("chain_anim")
                        or (
                            base_path is not None
                            and base_path.exists()
                            and base_path.stat().st_size > 0
                        )
                    )
                )
            )

            if img2img and not use_skin_i2i:
                if source_candidate is None:
                    skipped += 1
                    continue
                if exists and not force:
                    skipped += 1
                    continue
            elif not img2img and not use_skin_i2i:
                if exists and not force:
                    skipped += 1
                    continue
            elif use_skin_i2i and exists and not force and not img2img:
                skipped += 1
                continue

            # v3：给人物卡打标，build_prompt 注入独立姿势
            work_card = dict(card)
            if v3_mode and card["type"] == "人物":
                work_card["v3_pose"] = True
                work_card["vibe"] = work_card.get("vibe") or "onee"
            if v21_mode and card["type"] == "人物":
                work_card["v21_pose"] = True
                work_card["vibe"] = work_card.get("vibe") or "onee"

            prompt = build_prompt(work_card, style, channel)
            source_path = None
            if use_skin_i2i:
                if ref_path is not None:
                    source_path = str(ref_path)
                else:
                    source_path = str(base_path) if (base_path is not None and base_path.exists()) else None
                hook = card.get("signature_hook") or ""
                hook_line = f" Signature event look: {hook}." if hook else ""
                if card.get("chain_anim"):
                    # 连续帧动画：几乎锁死上一帧，只做微小姿势递进
                    prompt = (
                        "Image 1 is the PREVIOUS animation frame. "
                        "CRITICAL continuity: keep the SAME face, hair, body proportions, "
                        "outfit design and colors, accessories, background layout, "
                        "camera distance, framing and lighting. "
                        "Do NOT redesign the costume. Do NOT change the scene. "
                        "Only apply a SMALL pose/motion change as described — like an animation inbetween. "
                        "Output must look like the next frame of the same shot. "
                        f"Next micro-frame target: {prompt}"
                    )
                elif card.get("pose_only_ref"):
                    pose = card.get("unique_pose") or pose_for_id(card["id"])
                    prompt = (
                        "Image 1 is the ORIGINAL character portrait. "
                        "KEEP the exact same face, hair, costume design, colors, accessories and weapons. "
                        "Do NOT change into a swimsuit, bunny suit, qipao, wedding dress, or any other skin. "
                        "This is NOT a costume DLC. "
                        f"ONLY change the body pose to this alluring adult 18+ pose: {pose}. "
                        "New camera angle is OK. Adult body language. "
                        "Correct anatomy: two arms, two legs, five fingers each hand, "
                        "no extra limbs, no missing limbs, no fused fingers, no dislocated joints. "
                        "NO text, NO watermark, NO logo. "
                        f"Target: {prompt}"
                    )
                elif ref_path is not None:
                    if card.get("allure_ref"):
                        pose = pose_for_id(card["id"])
                        adult = (
                            "AGE-UP: redraw as an 18-plus adult woman with adult body proportions "
                            "while keeping hair, colors and signature accessories. "
                            if card.get("adultify") else ""
                        )
                        prompt = (
                            "Image 1 is the OFFICIAL character splash / 立绘. "
                            "Keep the same face identity, hairstyle, hair color, signature accessories. "
                            "Keep the official costume design and color palette so she is instantly recognizable. "
                            f"{adult}"
                            "Fit the SAME official outfit onto an adult 18+ body: longer legs, mature figure, "
                            "adult clothing proportions — do not invent a different costume theme. "
                            f"Unique adult pose, NOT a repeated side-standing stock pose: {pose}. "
                            "Correct human anatomy: two arms, two legs, five fingers each hand, no extra limbs, "
                            "no missing limbs, no fused fingers, no dislocated joints. "
                            "Vertical 2D anime gacha splash. NO text, NO watermark, NO logo, NO UI. "
                            f"Target: {prompt}"
                        )
                    else:
                        prompt = (
                            "Image 1 is the OFFICIAL character splash / 立绘 reference. "
                            "Keep the same recognizable face, hairstyle, costume silhouette, colors and identity. "
                            "Redraw as a vertical 2D anime bishoujo gacha card, adult 18+ body proportions, "
                            "clean cel-shading, Fate/Azur Lane quality. "
                            "Do NOT invent a different costume. Do NOT add text, watermark, logo or UI. "
                            f"Target: {prompt}"
                        )
                elif card.get("face_only_ref"):
                    lock = (
                        card.get("identity_lock")
                        or card.get("signature_hook")
                        or "the same face, eyes, hairstyle and hair color as Image 1"
                    )
                    prompt = (
                        "Image 1 is FACE AND HAIR reference for this one character only. "
                        f"Keep: {lock}. "
                        "Discard reference clothes, weapons and background. "
                        "Adult 18-plus tall woman, long legs, not chibi, not petite child body. "
                        f"{hook_line} "
                        f"{prompt}"
                    )
                else:
                    prompt = (
                        "Image 1 is the BASE character reference. "
                        "Keep the same recognizable face, hair identity and body type. "
                        "Completely change outfit and background to the limited event costume below; "
                        "pose may change to fit the event."
                        f"{hook_line} "
                        "The event costume must be instantly readable and distinct. "
                        f"Festival/season skin target: {prompt}"
                    )
            elif img2img:
                source_path = str(source_candidate)
                if v23_mode and card["type"] == "人物":
                    prompt = (
                        "将参考图中的二次元/插画角色转换为真实人像照片。"
                        "保留角色的年龄感、表情、发型、服装配色、气质和姿势。"
                        "真实面部结构，自然皮肤纹理，真实摄影光影，电影级写实风格，高质量人像摄影。"
                        "Not anime, not illustration, not 3D render, no text, no watermark. "
                        f"Identity {card.get('name')}. "
                    )
                elif v22_mode and card["type"] == "人物":
                    cloth = v22_for_card(card)
                    prompt = (
                        "Image 1 is the v2.1 character card. "
                        "KEEP the same face, hair, eye color, body type and identity. "
                        "Do NOT turn her into swimsuit, bunny, qipao or gym DLC. "
                        f"v2.2 outfit for THIS character only: {cloth}. "
                        "REPLACE the opaque dress. She must wear a visible silk dudou and a visible light silk veil in HER colors. "
                        "More bare skin. Do NOT only shorten the old costume. "
                        "NEVER the same white belly-band. "
                        "ANATOMY: one head, two arms, two legs, two hands, two feet, five fingers, no extra limbs. "
                        "Adult 18+ tall woman, thin-to-medium lips. NO text, NO watermark. "
                        f"v2.2 target: {prompt}"
                    )
                elif v21_mode and card["type"] == "人物":
                    cloth, scene, pose, camera = v21_for_card(card)
                    prompt = (
                        "Image 1 is the v2 character card. "
                        "KEEP the same face, hair, eye color, body type and character identity. "
                        "KEEP the same costume theme, colors and signature props — do NOT change into swimsuit, "
                        "bunny, qipao, gym suit or any other DLC skin. "
                        "Do NOT add torn / battle-damaged / shredded clothing. "
                        f"OUTFIT for THIS character only (do not apply a shared template): {cloth}. "
                        "If the outfit text says the fabric is thinner, change HER existing cloth only — "
                        "do NOT add a second gauze layer on top of intact clothes. "
                        f"SCENE must justify the pose: {scene}. "
                        f"CHARACTER-SPECIFIC POSE (do not invent a generic sexy template): {pose}. "
                        "ANATOMY LOCK: exactly one head, two arms, two legs, two feet, two hands, "
                        "no extra thigh, no third leg, no third hand, no fused or missing limbs, "
                        "joints bend the right way, full body readable. "
                        "Do NOT place a lying pose floating beside a fortress wall with no bed or floor. "
                        f"CAMERA: {camera}. "
                        "Adult 18+ body. Correct anatomy: two arms two legs, five fingers, "
                        "no extra limbs, no missing limbs. "
                        "NO identical white dudou on everyone. NO text, NO watermark. "
                        f"v2.1 target: {prompt}"
                    )
                elif v3_mode and card["type"] == "人物":
                    pose = pose_for_id(card["id"])
                    prompt = (
                        "Image 1 is the base character portrait from version 2. "
                        "KEEP the same face, hair color, hairstyle and character identity. "
                        "COMPLETELY CHANGE the pose — do NOT copy the side-standing / three-quarter stock pose. "
                        f"Required unique alluring adult pose: {pose}. "
                        "Keep a character-themed 18+ adult outfit: fitted wearable gacha fashion, "
                        "adult mature body, long legs. "
                        "Correct anatomy: two arms two legs, five fingers per hand, no extra limbs, "
                        "no missing limbs, no fused fingers, no dislocated joints. "
                        "New camera angle and composition. NO text, NO watermark, NO logo, NO signature. "
                        f"Character redesign target: {prompt}"
                    )
                else:
                    prompt = (
                        "Refine this image, keep character identity, "
                        f"improve costume and pose variety: {prompt}"
                    )

            job = {
                "id": card["id"],
                "name": card["name"],
                "type": card["type"],
                "rarity": card["rarity"],
                "series": pool["series"],
                "modest": bool(card.get("modest")),
                "path": path,
                "prompt": prompt,
                "negative_prompt": negative_for(work_card, style, channel),
                "festival": card.get("festival"),
                "season": card.get("season"),
                "base_id": base_id,
                "channel_index": job_i,
            }
            if source_path:
                job["source_path"] = source_path
            jobs.append(job)
            job_i += 1
    return jobs, skipped


def write_manifest(results: list[dict]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    previous: dict[str, dict] = {}
    if MANIFEST_PATH.exists():
        try:
            old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            previous = {item["id"]: item for item in old.get("cards", [])}
        except Exception:  # noqa: BLE001 - 旧清单损坏时直接重建
            previous = {}
    for item in results:
        previous[item["id"]] = item
    merged = sorted(previous.values(), key=lambda item: item["id"])
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total": len(merged),
        "ok": sum(1 for item in merged if item["status"] == "ok"),
        "failed": sum(1 for item in merged if item["status"] != "ok"),
        "cards": merged,
    }
    MANIFEST_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WaifuWish 卡面批量生成器")
    parser.add_argument(
        "--channel",
        help="生图渠道名，读取 config/channel.<名>.env（如 nai、grok）；默认用 config/channel.env",
    )
    parser.add_argument(
        "--channels",
        nargs="*",
        help="多渠道轮询，如 --channels grok grok2；失败自动换渠道",
    )
    parser.add_argument("--series", nargs="*", help="只生成指定系列（中文名或 series_id）")
    parser.add_argument("--types", nargs="*", help="只处理类型：人物 物品 景物")
    parser.add_argument("--ids", nargs="*", help="只处理指定 id 或中文名")
    parser.add_argument("--limit", type=int, help="每个系列最多处理前 N 张（调试用）")
    parser.add_argument("--workers", type=int, help="总并发线程数；若同时给 --channel-workers 则以各渠道之和为准")
    parser.add_argument(
        "--channel-workers",
        nargs="*",
        help="按渠道分配线程，如 grok=7 grok2=3（共 10 线程）",
    )
    parser.add_argument("--force", action="store_true", help="已存在的卡面也重新生成（文生图）")
    parser.add_argument(
        "--img2img",
        action="store_true",
        help="对已有卡面做图生图优化（需原图存在；走 /v1/images/edits）",
    )
    parser.add_argument(
        "--v3",
        action="store_true",
        help="第三版：独立姿势 + 色气服饰重设计；建议配合 --img2img --source-dir assets/cards_v2 --out-dir assets/cards_v3",
    )
    parser.add_argument(
        "--v23",
        action="store_true",
        help="v2.3：从 v2.2 图生图转为写实人像照片；默认输出 assets/cards_v2.3，不覆盖 v2/v2.1/v2.2",
    )
    parser.add_argument(
        "--v22",
        action="store_true",
        help="v2.2：从 v2.1 图生图，人设专属肚兜+薄纱+裸露；默认输出 assets/cards_v2.2，不覆盖 v2/v2.1",
    )
    parser.add_argument(
        "--v21",
        action="store_true",
        help="v2.1：从 v2 图生图改本命装色气剪裁+表情；默认输出 assets/cards_v2.1，不覆盖 v2",
    )
    parser.add_argument(
        "--v21-slot",
        type=int,
        default=0,
        help="v2.1 动作槽 0/1/2（每人 2–3 个固定动作轮换）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印最终提示词，不请求接口")
    parser.add_argument(
        "--out-dir",
        default="assets/cards_v2",
        help="输出目录（相对仓库根或绝对路径），默认 assets/cards_v2；旧库 assets/cards 不覆盖",
    )
    parser.add_argument(
        "--source-dir",
        help="图生图参考目录（如 assets/cards_v2）；输出仍写 --out-dir",
    )
    return parser


def main() -> int:
    global CHANNEL_POOL, V21_SLOT
    args = build_argparser().parse_args()
    V21_SLOT = max(0, int(args.v21_slot))
    if args.v23:
        if args.out_dir == "assets/cards_v2":
            args.out_dir = "assets/cards_v2.3"
        if not args.source_dir:
            args.source_dir = "assets/cards_v2.2"
        args.img2img = True
    if args.v22:
        if args.out_dir == "assets/cards_v2":
            args.out_dir = "assets/cards_v2.2"
        if not args.source_dir:
            args.source_dir = "assets/cards_v2.1"
        args.img2img = True
    if args.v21:
        if args.out_dir == "assets/cards_v2":
            args.out_dir = "assets/cards_v2.1"
        if not args.source_dir:
            args.source_dir = "assets/cards_v2"
        args.img2img = True
    set_out_dir(args.out_dir)
    set_source_dir(args.source_dir)
    CHANNEL_POOL = load_channel_pool(args.channels, args.channel)
    config = CHANNEL_POOL[0]
    style = json.loads(STYLE_PATH.read_text(encoding="utf-8"))
    pools = load_pools(args.series)
    channel_name = str(config.get("WAIFU_IMAGE_CHANNEL") or args.channel or "")
    # 多 grok 时按 grok 软化规则建 prompt
    if any(is_grok_channel(c.get("WAIFU_IMAGE_CHANNEL")) for c in CHANNEL_POOL):
        channel_name = "grok"
    v3_mode = bool(args.v3)
    v21_mode = bool(args.v21)
    v22_mode = bool(args.v22)
    v23_mode = bool(args.v23)
    if v3_mode and not args.img2img:
        log("[提示] --v3 建议加 --img2img 与 --source-dir；本次按文生图+独立姿势处理")
    jobs, skipped = build_jobs(
        pools,
        style,
        args.limit,
        args.force,
        channel_name,
        type_filter=args.types,
        img2img=bool(args.img2img),
        ids=args.ids,
        v3_mode=v3_mode,
        v21_mode=v21_mode,
        v22_mode=v22_mode,
        v23_mode=v23_mode,
    )

    skin_n = sum(1 for j in jobs if j.get("source_path") and j.get("base_id"))
    i2i_n = sum(1 for j in jobs if j.get("source_path")) - skin_n
    txt_n = len(jobs) - skin_n - i2i_n
    if args.img2img or i2i_n:
        mode = "img2img"
    elif skin_n and txt_n:
        mode = f"mixed(skin{skin_n}+txt{txt_n})"
    elif skin_n:
        mode = f"festival-skin({skin_n})"
    else:
        mode = "txt2img"
    if v3_mode:
        mode = f"v3-{mode}"
    if v21_mode:
        mode = f"v21-{mode}"
    if v22_mode:
        mode = f"v22-{mode}"
    if v23_mode:
        mode = f"v23-{mode}"
    ch_label = "+".join(c.get("WAIFU_IMAGE_CHANNEL", "?") for c in CHANNEL_POOL)
    src_label = str(SOURCE_DIR.relative_to(ROOT)) if SOURCE_DIR else "-"
    log(
        f"渠道 {ch_label} (轮询{len(CHANNEL_POOL)}) | 模式 {mode} | "
        f"卡池 {len(pools)} 个 | 待生成 {len(jobs)} 张 | 已跳过 {skipped} 张 | "
        f"模型 {config['WAIFU_IMAGE_MODEL']} {config['WAIFU_IMAGE_SIZE']} | "
        f"输出 {OUT_DIR.relative_to(ROOT)} | 参考 {src_label}"
    )
    if args.dry_run:
        for job in jobs:
            log(f"--- {job['id']} {job['name']} [{job['type']}/{job['rarity']}] -> {job['path'].name}")
            log(job["prompt"][:500])
        log(f"[dry-run] 共 {len(jobs)} 条提示词，未调用接口")
        return 0
    if not jobs:
        log("没有需要生成的卡面（用 --force 可重新生成）")
        return 0

    workers_map = parse_channel_workers(args.channel_workers, CHANNEL_POOL)
    slots = setup_channel_slots(CHANNEL_POOL, workers_map)
    for i, job in enumerate(jobs):
        job["channel_name"] = slots[i % len(slots)]
    workers = max(1, args.workers or sum(workers_map.values()) or int(config["WAIFU_IMAGE_WORKERS"]))
    # 有渠道配额时总线程=配额之和，避免超过信号量空转
    if args.channel_workers:
        workers = max(1, sum(workers_map.values()))
    slot_desc = "+".join(f"{k}={v}" for k, v in workers_map.items())
    log(f"线程 {workers}（{slot_desc}）")
    counter = {"total": len(jobs), "done": 0, "failed": 0}
    started = time.time()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(generate_one, job, config, counter) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())

    write_manifest(results)
    elapsed = time.time() - started
    failed = [item for item in results if item["status"] != "ok"]
    log(
        f"完成：成功 {len(results) - len(failed)} / {len(results)}，"
        f"耗时 {elapsed / 60:.1f} 分钟，{workers} 线程，渠道 {ch_label}"
    )
    if failed:
        log("失败清单：")
        for item in failed:
            log(f"  {item['id']} {item['name']} -> {item.get('error', '')}")
        log("重跑一次即可只补失败的（已成功的会自动跳过）")
    log(f"清单：{MANIFEST_PATH.relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
