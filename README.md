# WaifuWish 数据仓库

二次元抽卡游戏 **WaifuWish** 的人设与立绘数据。不含渠道密钥。

主工程：https://github.com/liyw0205/WaifuWish

## 目录

```
data/pools/          v2 人设 JSON（六主池，各 52 张人物）
  fengshen.json      封神
  honghuang.json     洪荒
  xiyou.json         西游
  shindai.json       神代
  greek.json         希腊
  nordic.json        北欧
data/prompt_style.json   生图风格后缀
assets/illust/       v2.2 立绘（二次元插画，312 张）
assets/cos/          v2.3 COS 立绘（由 v2.2 图生图转写实人像，312 张）
tools/gen_cards.py   批量生图脚本
config/*.env.example 渠道配置样例（无密钥）
```

## 立绘版本

| 路径 | 版本 | 含义 |
|------|------|------|
| `assets/illust/` | v2.2 | **立绘**：按人设出的二次元卡面（本命色肚兜 / 薄纱 / 露肤剪裁） |
| `assets/cos/` | v2.3 | **COS 立绘**：把 v2.2 立绘图生图转成真实人像照片，保留年龄感、表情、发型、服装配色、气质和姿势 |

文件名：`<系列ID>_<系列>/<卡号>_<名字>.png`  
例：`assets/illust/FS_封神/FS-002_哪吒.png` ↔ `assets/cos/FS_封神/FS-002_哪吒.png`

## 人设 JSON

每张人物卡至少包含：

| 字段 | 说明 |
|------|------|
| `id` | 如 `FS-002` |
| `name` | 中文名 |
| `type` | `人物` |
| `rarity` | UR / SSR / SR / R |
| `vibe` | 气质，主池人物用 `onee`（18+ 成年） |
| `prompt` | 人设英文提示：发色发型、眼睛、本命装、招牌道具、场景 |

神话幼年角色（哪吒等）在人设里仍按 **18+ 成年女性** 写。

## 从立绘生成 COS 立绘

需要本机已有 v2.2 图，以及自己的图生图渠道（本仓库不提供 key）。

```bash
# 1. 复制样例，填入自己的 BASE_URL 与 API_KEY
mkdir -p config
cp config/channel.gpt.env.example config/channel.gpt.env

# 2. 图生图：illust → cos
python3 tools/gen_cards.py --v23 \
  --channel gpt --channel-workers gpt=10 --workers 10 \
  --source-dir assets/illust --out-dir assets/cos \
  --types 人物 --series 封神 洪荒 西游 神代 希腊 北欧
```

`--v23` 使用统一写实提示词：将二次元/插画转为真实人像照片，保留年龄感、表情、发型、服装配色、气质和姿势；真实面部结构、自然皮肤、摄影光影、电影级写实。

Grok 兼容渠道走 JSON edits；`gpt` / `gpt-image-*` 走 `multipart/form-data`。

## 密钥

- **不要**把 `config/channel.*.env` 或任何 API key 提交进本仓库
- 只用 `*.env.example`
- `.gitignore` 已忽略 `*.env`

## 许可

人设与立绘仅供本项目使用。请勿把渠道密钥写进 issue / PR。
