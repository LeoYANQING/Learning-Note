# Learning-Note
 This the repository for Leo Sin to recording the learning notes

我得记忆力很差，很多算法即便学过一次但是之后又忘记，重新查看相关论文呢和别人的博客都写的太泛化太high level，重新理解起来又需要举例，实在是浪费时间，为了节省我得时间，总结这个博客，关于博士期间用到的算法和具体的例子解释，便于查找。

## 发布博客

博客文章使用 Markdown 编写，并在文件开头添加 Jekyll 风格的元数据。推荐格式如下：

```markdown
---
title: "文章标题"
date: 2026-07-25
excerpt: "列表页显示的简短摘要。"
tags:
  - topic
---

正文从这里开始。
```

个人主页会定期从这个仓库同步带有 `title` 和 `date` 的 Markdown 文件，在 `/blog/` 页面展示。文章可以放在子目录中；文件名推荐使用 `.md` 后缀。需要立即更新时，可以在个人主页仓库的 Actions 页面手动运行 `Sync Learning-Note blog`。

公式建议使用 `\(...\)` 表示行内公式、`$$...$$` 表示独立公式；代码块请标注语言，例如 ```` ```python ````，这样主页的 MathJax 和代码高亮才能正常工作。
