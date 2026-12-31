#!/usr/bin/env python3
"""Exercise shared HTML validation with disposable pages; no Hugo or network."""
import os
from pathlib import Path
import tempfile
import unittest

from validate_blog import (Page, article_file_errors, check_html_pages, exercise_errors,
                           experiment_errors, recommendation_errors, shared_search_errors,
                           topic_stage_ids, unpack_filter_data)


class HTMLValidationTests(unittest.TestCase):
    def test_article_tag_catalog(self):
        tags = [dict(name="C++", url="/project/tags/c++/"), dict(name="机器人", url="/project/tags/机器人/")]
        data = dict(tags=tags, articles=[dict(tags=[1, 0]), dict(tags=[0]), dict(tags=[])])
        rows = unpack_filter_data(data)
        self.assertEqual([row["tags"] for row in rows], [tags[::-1], tags[:1], []])
        self.assertEqual(data["articles"][0]["tags"], [1, 0])
        for ids in (None, "0", [False], [-1], [2], ["0"], [1.5]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                unpack_filter_data(dict(tags=tags, articles=[dict(tags=ids)]))
        for bad in (None, tags * 2, [dict(name="C", url="//other/")], [None], [{}]):
            with self.subTest(tags=bad), self.assertRaises(ValueError):
                unpack_filter_data(dict(tags=bad, articles=[]))

    def test_both_menus_can_find_the_same_experiments_and_paths(self):
        pages = {route: {"title": route, "data": {"": "目录"}}
                 for route in ("/posts/", "/learning-paths/", "/experiments/", "/experiments/two-second-cart/",
                               "/experiments/two-second-cart/practice/")}
        other = {**pages, "/zh-cn/projects/": {"title": "项目"}}
        shared = {"en": pages, "zh-cn": other}
        self.assertEqual(shared_search_errors(shared), [])
        for route, item in pages.items():
            with self.subTest(route=route):
                other.pop(route)
                self.assertIn(route, shared_search_errors(shared)[0])
                for invalid in ([], {**item, "data": {}}, {**item, "title": ""}):
                    other[route] = invalid
                    self.assertIn("Missing shared search page", shared_search_errors(shared)[0])
                other[route] = {**item, "data": {"": "旧内容"}}
                self.assertIn("differs", shared_search_errors(shared)[0])
                other[route] = item

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="blog-html-validation-")
        self.addCleanup(self.temp.cleanup)
        self.public = Path(self.temp.name).resolve()

    def write(self, name, text):
        path = self.public / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def check(self, **options):
        pages = {path: Page(path.read_text(encoding="utf-8"))
                 for path in self.public.rglob("*.html")}
        return check_html_pages(self.public, pages, **options)

    def test_missing_image_on_both_language_homes(self):
        for name in ("index.html", "zh-cn/index.html"):
            self.write(name, '<img src="/orca-avatar.webp" alt="Orca">')
        result = self.check()
        self.assertEqual(result["html_pages_checked"], 2)
        self.assertEqual(result["local_references_checked"], 2)
        self.assertCountEqual(result["errors"], [
            "Missing local target: index.html -> /orca-avatar.webp",
            "Missing local target: zh-cn/index.html -> /orca-avatar.webp",
        ])
        self.write("orca-avatar.webp", "image fixture")
        self.assertEqual(self.check()["errors"], [])

    def test_non_article_anchors_and_valid_unicode_fragment(self):
        self.write("projects/index.html", '<a href="/zh-cn/projects/#%E5%AE%9E%E9%AA%8C">valid</a>'
                   '<a href="/labs/demo/#missing">missing</a>')
        self.write("zh-cn/projects/index.html", '<h1 id="实验">Project</h1>')
        self.write("labs/demo/index.html", '<h1 id="experiment">Lab</h1>')
        self.assertEqual(self.check()["errors"], [
            "Missing anchor: projects/index.html -> /labs/demo/#missing"])

    def test_duplicate_ids_and_figure_labels_outside_collections(self):
        self.write("index.html", '<h1 id="same">Home</h1><span id="same">Again</span>')
        self.write("labs/demo/index.html", '<span class="article-figure__number">图 1</span>'
                   '<span class="article-figure__number">图<span>1</span></span>')
        self.assertCountEqual(self.check()["errors"], [
            "Duplicate HTML ids: index.html: ['same']",
            "Duplicate figure labels: labs/demo/index.html: ['图1']",
        ])

    def test_missing_alt_on_recovery_page_but_allow_decorative_image(self):
        self.write("404.html", '<img src="/icon.svg"><img src="/icon.svg" alt="">')
        self.write("icon.svg", '<svg xmlns="http://www.w3.org/2000/svg"/>')
        self.assertEqual(self.check()["errors"], ["Missing image alt: 404.html -> /icon.svg"])

    def test_numbered_links_follow_the_caption_not_the_fragment_name(self):
        prefix = ('<a href="#figure-1">图 <strong>2</strong></a>'
                  '<a href="#%E7%89%B9%E5%86%99">图&nbsp;3</a>'
                  '<a href="https://example.org/#figure-1">图 1</a>'
                  '<a href="#chapter">图 7</a><h2 id="chapter">Other</h2>')
        figures = ('<figure id="figure-1"><figcaption>'
                   '<span class="article-figure__number">图 2</span></figcaption></figure>'
                   '<figure id="特写"><span class="article-figure__number">图<span>3</span></span></figure>')
        self.write("index.html", prefix + figures)
        self.assertEqual(self.check()["errors"], [])
        self.write("index.html", prefix + figures + '<a href="#figure-1">图 1</a>')
        self.assertEqual(self.check()["errors"], [
            "Figure number mismatch: index.html: 图1 -> #figure-1 (图2)"])

    def test_case_title_collects_only_the_visible_heading_text(self):
        page = Page('<h2>Other</h2><h2 id="worked-case">A &amp; B <code>c&#43;&#43;</code>？'
                    '<a class="subheading-anchor" href="#worked-case"></a></h2><p>Answer</p>')
        self.assertEqual(page.case_title, "A & B c++？")
        self.assertEqual(Page('<a href="#worked-case">Link</a>').case_title, "")

    def test_downloads_have_the_same_files_and_first_explaining_chapter(self):
        guide = ('<aside class="blog-reading-guide"><ul id="article-files"><li>'
                 '<div class="blog-file"><a id="article-file-tool.py" href="../demo/tool.py" download="tool.py">tool.py</a>'
                 '<a href="#%E4%B8%80">正文</a></div></li></ul></aside>')
        body = ('<h2 id="一" data-hextra-search-id="一">First</h2>'
                '<a href="../demo/./tool.py">file</a><h2 id="later" data-hextra-search-id="later">Later</h2>'
                '<a href="../demo/tool.py">repeat</a><a href="https://example.org/other.py">External</a>'
                '<a href="assets/example.svg">Image</a><a href="#later">Fragment</a>')
        self.write("source/posts/demo/tool.py", "hello")
        output = self.write("posts/demo/tool.py", "hello")

        def check(text):
            return article_file_errors(Page(text), self.public / "source", self.public, "posts/other")

        self.assertEqual(check(guide + body), [])
        self.assertEqual(check("<p>No files</p>"), [])
        self.write("source/posts/Demo/tool.py", "hello")
        self.assertEqual(article_file_errors(Page((guide + body).replace("../demo/", "")),
                                             self.public / "source", self.public, "posts/Demo"), [])
        for html in (guide, body, guide.replace("article-file-tool.py", "missing") + body,
                     guide + guide + body, guide.replace("article-files", "other") + body,
                     guide.replace("#%E4%B8%80", "#later") + body, guide.replace('download="tool.py"',
                     'download="renamed.py"') + body, (guide + body).replace("../demo", "../../other")):
            with self.subTest(html=html):
                self.assertTrue(check(html))
        # Make a cached file comparison fail deterministically, including
        # on filesystems that normally distinguish successive writes.
        timestamp = output.stat()
        output.write_text("stale", encoding="utf-8")
        os.utime(output, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
        self.assertTrue(check(guide + body))
        output.unlink()
        self.assertTrue(check(guide + body))

    def test_rendered_exercises_and_practical_commands(self):
        source = ('<h3 id="公式"><span id="short">计算</span></h3>'
                  '<details><summary>Other</summary>Supplement</details>'
                  '<details class="blog-question"><summary>1. A &amp; B？</summary>'
                  '<p>解释</p><p><a href="#short">回看计算</a></p></details>'
                  '<p><strong>动手验收</strong> 运行 <code>test --check</code>。</p>')
        checks = ["A & B？", "运行 `test --check`。"]
        for fragment in ("#short", "#%E5%85%AC%E5%BC%8F"):
            self.assertEqual(exercise_errors(Page(source.replace("#short", fragment)), checks), [])
        for before, after in (
            ("1. ", "2. "), ("解释", " "), ("#short", "#missing"), ("回看计算", ""),
            ("<h3 ", "<p "), ("test --check", "test –check"), ("动手验收", ""),
            ('class="blog-question"', 'open class="blog-question"'), ("blog-question", "other"),
        ):
            with self.subTest(change=before):
                altered = source.replace(before, after)
                self.assertTrue(exercise_errors(Page(altered), checks))
        self.assertTrue(exercise_errors(Page(source + source), checks))

    def test_experiment_guide_matches_its_section_and_draft_visibility(self):
        post = "posts/demo/index.md"
        other = "posts/hidden/index.md"
        group = [dict(items=[
            dict(post=post, id="first", shortcode="camera"),
            dict(post=post, id="second", shortcode="clock"),
            dict(post=other, id="draft", standalone="/labs/example/"),
        ])]
        source = ('<aside class="blog-reading-guide"><div id="article-experiments">'
                  '<a href="#try-first">A</a><a href="#try-second">B</a></div></aside>'
                  '<div class="blog-experiment" id="try-first"><link rel="stylesheet">'
                  '<section class="camera"></section></div>'
                  '<div class="blog-experiment" id="try-second"><section data-clock></section></div>')
        index = ('<a class="experiment-index__open" href="/posts/demo/#try-first">A</a>'
                 '<a class="experiment-index__open" href="/posts/demo/#try-second">B</a>')

        def check(text=source, hub=index):
            pages = {post: ("/posts/demo/", Page(text)), other: ("/posts/hidden/", None)}
            return experiment_errors(group, pages, Page(hub), {post})

        self.assertEqual(check(), ([], {"/posts/demo/": "/posts/demo/#article-experiments"}))
        for old, new in (("camera", "other"), ("data-clock", "data-camera"),
                         ("#try-first", "#try-second"), ('id="try-first"', 'id="other"')):
            self.assertTrue(check(source.replace(old, new))[0])
        self.assertTrue(check(hub=index + '<a class="experiment-index__open" href="/labs/example/">C</a>')[0])

    def test_topic_neighbors_and_recommendations_share_one_card(self):
        def card(name):
            return (f'<a class="blog-related__card" href="/{name}/"><span>Title</span>'
                    f'<span class="blog-related__description">{name} &amp; b?</span></a>')
        a, b = card("a"), card("b")
        cases = {"/a/": "a & b?", "/b/": "b & b?"}

        def check(text):
            return recommendation_errors(Page(text), "/c/", ["/a/"], ["/b/", "/a/"], cases)
        self.assertEqual(check(a+b), [])
        self.assertTrue(check(a+b+a))
        self.assertTrue(check(b+a))
        self.assertTrue(check(a))
        self.assertTrue(check(a+b+card("c")))
        self.assertTrue(check(a+b.replace("b?", "missing")))

    def test_stage_boundaries_survive_draft_filtering(self):
        a = dict(id="one", first="draft.md", title="Start", goal="Draw")
        b = dict(id="two", first="b.md", title="Finish", goal="Check")
        topic = dict(id="route", posts=["draft.md", "a.md", "b.md"], stages=[a, b])
        self.assertEqual(topic_stage_ids(topic), {
            "draft.md": "route-one", "a.md": "route-one", "b.md": "route-two"})
        for stages in ([], [b], [b, a], [a, a], [a, dict(b, id="one")],
                       [a, dict(b, first="draft.md")], [a, dict(b, first="missing.md")]):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                topic_stage_ids(dict(topic, stages=stages))

    def test_math_warning_and_global_or_selected_strictness(self):
        self.write("projects/index.html", '<p>$$</p>')
        self.write("labs/demo/index.html", '<p>$$</p>')
        result = self.check()
        self.assertEqual(result["errors"], [])
        self.assertEqual(len(result["unrendered_math_warnings"]), 2)
        self.assertCountEqual(self.check(strict_math=[])["errors"], result["unrendered_math_warnings"])
        selected = self.check(strict_math=["projects/index.html"])
        self.assertEqual(selected["errors"], ["Unrendered display math: projects/index.html: ['$$']"])
        self.assertEqual(len(selected["unrendered_math_warnings"]), 2)

    def test_external_links_and_literal_markup_are_not_local_failures(self):
        self.write("index.html", '<a href="https://example.invalid/missing#absent">external</a>'
                   '<a href="mailto:reader@example.invalid">email</a>'
                   '<a href="/projects/#present">project</a>'
                   '<pre><code>&lt;a href="/missing/#absent"&gt;Example&lt;/a&gt;\n$$</code></pre>'
                   '<code>$$</code><script>const literal="$$"</script>'
                   '<math><semantics><annotation>$$</annotation></semantics></math>')
        self.write("projects/index.html", '<h1 id="present">Project</h1>')
        result = self.check(strict_math=[])
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["unrendered_math_warnings"], [])
        self.assertEqual(result["local_references_checked"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
