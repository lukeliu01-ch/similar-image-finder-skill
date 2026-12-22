# similar-image-finder

WorkBuddy Skill：给定一张查询图片，在本地文件夹与网络共享（UNC）中递归查找**纹理、颜色相似**的图片，按相似度排序并生成可点击打开原文件的 HTML 报告。

纯 Pillow + NumPy 实现，无需 OpenCV、无需下载模型。扫描全程只读，缓存与报告仅写入独立目录，绝不改动源目录。

## 特性

- 纹理优先（uniform LBP 双尺度 + HOG 梯度方向 + 16×16 空间结构），颜色辅助（HSV 直方图 + RGB 矩）
- 支持本地目录与 UNC 网络共享递归扫描，大尺寸 TIFF/JPEG 安全降采样
- 增量特征缓存（mtime + size），二次搜索秒级
- `--map-originals`：索引 JPG/TIF 预览，报告链接指向同名 PSB/TIF 原文件
- 自包含 HTML 报告（缩略图内嵌 base64，含「打开原文件 / 打开文件夹」）+ 可选 CSV

## 安装到 WorkBuddy

1. 点击 **Code → Download ZIP** 下载本仓库，解压得到 `similar-image-finder/` 文件夹。
2. 将该文件夹复制到：
   - Windows：`C:\Users\<用户名>\.workbuddy\skills\`
   - macOS / Linux：`~/.workbuddy/skills/`
3. 重启或刷新 WorkBuddy，直接说：**「在 XX 目录找和这张图相似的图」** 即可触发。

也可把本仓库 URL 发给 WorkBuddy，让其代为安装。

## 命令行独立使用

仅依赖 Python 3.10+：

```bash
pip install pillow numpy
```

一步完成索引 + 搜索 + 报告：

```bash
python similar-image-finder/scripts/find_similar.py run \
  --query "/path/to/query.jpg" \
  --dirs "/path/to/images" "\\\\server\\share\\design-resources" \
  --cache "~/.cache/similar-image-finder" \
  --report "./similar-images-report.html" \
  --top 24 --workers 4 --map-originals
```

复用缓存做多次搜索：

```bash
python similar-image-finder/scripts/find_similar.py index --dirs "/path/to/images" --cache "~/.cache/similar-image-finder"
python similar-image-finder/scripts/find_similar.py search --query "/path/to/another.jpg" --cache "~/.cache/similar-image-finder" --report "./report.html"
```

## 参数

| 参数 | 说明 |
|---|---|
| `--query` | 查询图片路径（`search` / `run` 必填） |
| `--dirs` | 待扫描目录，可多个，递归（`index` / `run` 必填） |
| `--cache` | 缓存目录，须可写且**不要放在只读共享目录内** |
| `--report` | HTML 报告输出路径 |
| `--csv` | 可选 CSV 导出 |
| `--top` | 返回条数，默认 24 |
| `--min-score` | 最低相似度阈值，默认 0 |
| `--workers` | 并行进程数，默认 4 |
| `--refresh` | 强制重新提取全部特征 |
| `--map-originals` | 用预览图索引、报告同名 PSB/TIF 原文件 |
| `--weights` | 覆盖各层权重，JSON 字符串 |
| `--no-thumbs` | 跳过缩略图，最快纯文本输出 |

## 权重调节

默认：`lbp_r1` 0.22、`lbp_r2` 0.22、`hog` 0.16、`color` 0.20、`layout` 0.20（纹理+结构 80%，颜色 20%），自动归一化。

- 更偏纹理：`'{"lbp_r1":0.3,"lbp_r2":0.3,"hog":0.25,"color":0.10,"layout":0.05}'`
- 更偏颜色：`'{"color":0.45,"lbp_r1":0.15,"lbp_r2":0.15,"hog":0.15,"layout":0.10}'`
- 找同源变体（缩放/调色）：提高 `layout`

详见 `similar-image-finder/references/algorithm.md`。

## 目录结构

```
similar-image-finder/
├── SKILL.md                      # WorkBuddy 技能定义
├── scripts/
│   ├── find_similar.py           # 索引 / 搜索 / 报告 CLI
│   └── image_features.py         # 635 维特征提取（纯 numpy/PIL）
├── assets/
│   └── report_template.html      # HTML 报告模板
└── references/
    └── algorithm.md              # 算法、调参与排障
```

## License

MIT — 见 [LICENSE](LICENSE)。
