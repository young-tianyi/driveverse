# Design references — 2026-11-30

本轮是面向 DriveVerse 的原创静态实现，不复制参考站点源码或媒体。

1. **ZipMap — CVPR 2026**
   - https://haian-jin.github.io/ZipMap/
   - 本轮读取页面并查看首屏，页面可见 CVPR 2026 标识。
   - 迁移：短项目名的视觉主次、核心视频优先、交互例子先于深层方法说明。
   - 未将其会议身份迁移为 DriveVerse 的录用身份。
2. **Nerfstudio**
   - https://docs.nerf.studio/
   - https://github.com/nerfstudio-project/nerfstudio
   - GitHub API 本轮读取：12,274 stars（动态计数，2026-11-30 快照）。
   - 迁移：按任务组织内容、清晰导航、模块化能力说明。未复用其文档侧栏外观。
3. **gsplat**
   - https://docs.gsplat.studio/main/
   - https://github.com/nerfstudio-project/gsplat
   - GitHub API 本轮读取：5,982 stars（动态计数，2026-11-30 快照）。
   - 迁移：示例和具体能力相邻呈现；模型切换直接展示真实成果。

参考范围覆盖今年相关顶会样本及高星开源项目，未声称完成顶刊样本调研。

## DriveVerse 自有视觉

继承最终宣传片的象牙白、陶土橙，以深绿文字与浅鼠尾草绿区块扩展网页层级。搭配大号无衬线项目名和少量衬线斜体；视频、真实案例与框架图构成内容主体。没有添加奖项、录用信息、虚构作者、机构或无效外链。

## 2026-12-03 redesign

Primary visual reference: https://depthcore-intelligence.github.io/report/ . Verified palette: ivory #FAF9F5, ink #141413, secondary ink #4A4944, clay #D97757. Adopted 680px reading columns, 1080px figure/table width, restrained serif headings and direct technical titles. Removed promotional slogans, colored italic headings and decorative section numbering. Research data, film, author omission and empty paper/code links retained. Anti-template guidance consulted: Anthropic frontend-design and Unslop by Damir Sokolovsky (https://github.com/heydamir/unslop, CC-BY-4.0). No third-party code or imagery copied.

## Narrative restructure

DepthCore report was used for its problem → technical choice → visual evidence → measured results sequence. DriveVerse now follows problem → method → dynamic examples → reference-grounded evaluation → results and limitations. Removed repeated abstract, scale-stat strip, still-image filters/dialog, simplified flow cards, and static model thumbnails. Added playable excerpts from the unchanged final project film, with explicit provenance captions. Palette retained.
