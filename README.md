# WaifuWish 数据仓库

二次元抽卡游戏 **WaifuWish** 的人设与立绘。不含渠道密钥。

主工程：https://github.com/liyw0205/WaifuWish

## 目录

```
data/pools/              人设 JSON（六主池，各 52 张人物）
  fengshen.json          封神
  honghuang.json         洪荒
  xiyou.json             西游
  shindai.json           神代
  greek.json             希腊
  nordic.json            北欧
data/prompt_style.json   生图风格后缀
assets/illust/           立绘（二次元插画，312 张）
assets/cos/              COS 立绘（写实人像，312 张）
tools/gen_cards.py       批量生图脚本
config/*.env.example     渠道配置样例（无密钥）
```

立绘较大，按池打包放在 [Releases](https://github.com/liyw0205/WaifuWish-data/releases)。解压到对应目录即可。

## 立绘与 COS 立绘

| 路径 | 含义 |
|------|------|
| `assets/illust/` | **立绘**：按人设出的二次元卡面 |
| `assets/cos/` | **COS 立绘**：把立绘转成真实人像照片，保留年龄感、表情、发型、服装配色、气质和姿势 |

文件名：`<系列ID>_<系列>/<卡号>_<名字>.png`  
例：`assets/illust/FS_封神/FS-002_哪吒.png` 对应 `assets/cos/FS_封神/FS-002_哪吒.png`

Release 包名：

- `illust-FS.zip` / `illust-HH.zip` / `illust-XY.zip` / `illust-SD.zip` / `illust-GR.zip` / `illust-NE.zip`
- `cos-FS.zip` / `cos-HH.zip` / `cos-XY.zip` / `cos-SD.zip` / `cos-GR.zip` / `cos-NE.zip`

```bash
# 立绘 → assets/illust/
unzip illust-FS.zip -d assets/illust

# COS 立绘 → assets/cos/
unzip cos-FS.zip -d assets/cos
```

## 人设 JSON

每张人物卡至少包含：

| 字段 | 说明 |
|------|------|
| `id` | 如 `FS-002` |
| `name` | 中文名 |
| `type` | `人物` |
| `rarity` | UR / SSR / SR / R |
| `vibe` | 气质 |
| `prompt` | 人设英文提示：发色发型、眼睛、本命装、招牌道具、场景 |

## 从立绘生成 COS 立绘

需要本机已有立绘，以及自己的图生图渠道（本仓库不提供 key）。

```bash
mkdir -p config
cp config/channel.gpt.env.example config/channel.gpt.env
# 填入自己的 BASE_URL 与 API_KEY

python3 tools/gen_cards.py --v23 \
  --channel gpt --channel-workers gpt=10 --workers 10 \
  --source-dir assets/illust --out-dir assets/cos \
  --types 人物 --series 封神 洪荒 西游 神代 希腊 北欧
```

统一提示词：将参考图中的二次元/插画角色转换为真实人像照片，保留年龄感、表情、发型、服装配色、气质和姿势；真实面部结构、自然皮肤纹理、真实摄影光影、电影级写实。

`gpt` / `gpt-image-*` 图生图走 `multipart/form-data`。

## 密钥

- 不要把 `config/channel.*.env` 或任何 API key 提交进本仓库
- 只用 `*.env.example`
- `.gitignore` 已忽略 `*.env`

## 许可

人设与立绘仅供本项目使用。请勿把渠道密钥写进 issue / PR。
