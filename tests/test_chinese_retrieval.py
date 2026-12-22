"""Offline regression coverage for the first Chinese retrieval increment."""

import unittest

from lang_config import (
    detect_language,
    extract_chinese_dates,
    extract_date_tokens,
    fallback_relation,
    match_relation,
    tokenize,
)


class ChineseLanguageTests(unittest.TestCase):
    def test_han_tokens_match_inside_unspaced_text(self):
        query = tokenize("数据库索引")
        document = tokenize("本周数据库索引完成优化")
        self.assertTrue(query)
        self.assertTrue(set(query).issubset(document))

    def test_mixed_latin_and_han_and_punctuation(self):
        self.assertEqual(tokenize("Redis 数据库。缓存"), ["redis", "数据", "据库", "缓存"])
        self.assertEqual(tokenize("数据库 SQL", "zh"), ["数据", "据库", "sql"])
        self.assertEqual(tokenize("以及", "zh"), [])
        self.assertEqual(tokenize("水"), ["水"])
        self.assertIn("数据", tokenize("数据库 と Redis"))

    def test_latin_languages_remain_unchanged(self):
        self.assertEqual(tokenize("The café and database"), ["cafe", "database"])
        self.assertEqual(tokenize("Die Datenbank und der Index", "de"), ["datenbank", "index"])
        self.assertEqual(detect_language("The users are in the room"), "en")

    def test_detect_chinese_but_not_kana_or_hangul(self):
        self.assertEqual(detect_language("Redis 数据库"), "zh")
        self.assertNotEqual(detect_language("日本語のテスト"), "zh")
        self.assertNotEqual(detect_language("한글資料"), "zh")

    def test_dates_preserve_longest_month_name(self):
        for date in ("2026年11月22日", "2026年十一月"):
            tokens = extract_date_tokens(date)
            self.assertIn(date, tokens)
            self.assertIn("2026", tokens)
            self.assertIn("十一月", tokens)
            self.assertNotIn("一月", tokens)
        self.assertIn("三月", extract_date_tokens("2026年3月"))
        self.assertIn("january", extract_date_tokens("January 2026"))

    def test_normalized_dates_keep_month_and_day_precision(self):
        self.assertEqual(extract_chinese_dates("2026年11月22日 2026年十一月22日"), {(2026, 11, 22)})
        self.assertEqual(extract_chinese_dates("2026年十一月 2026年01月"), {(2026, 11, None), (2026, 1, None)})
        self.assertEqual(extract_chinese_dates("2026年二月29日 2026年11月99日"), set())

    def test_temporal_terms_and_wikilink_inference(self):
        tokens = tokenize("截止日期和会议")
        self.assertIn("截止日期", tokens)
        self.assertIn("会议", tokens)
        self.assertEqual(match_relation("项目负责", "zh"), "负责")
        self.assertEqual(match_relation("服务使用", "zh"), "使用")
        self.assertIsNone(match_relation("以及", "zh"))
        self.assertEqual(fallback_relation("zh"), "关联")


class ChineseRetrieverTests(unittest.TestCase):
    def test_bm25_ranks_relevant_chinese_document(self):
        from geode_graph import BM25ChunkRetriever
        from llama_index.core.graph_stores import SimplePropertyGraphStore
        from llama_index.core.graph_stores.types import ChunkNode

        graph = SimplePropertyGraphStore()
        graph.upsert_nodes([
            ChunkNode(id_="database", text="技术团队本周完成数据库索引优化并记录了测试结果和性能指标。",
                      properties={"file_name": "database.md"}),
            ChunkNode(id_="travel", text="旅行小组安排秋季登山活动并准备了交通计划和住宿信息。",
                      properties={"file_name": "travel.md"}),
        ])
        result = BM25ChunkRetriever(graph).retrieve("数据库索引")
        self.assertTrue(result)
        self.assertEqual(result[0].node_id, "database")
        self.assertEqual(result[0].metadata["file_name"], "database.md")

    def test_temporal_retriever_finds_chinese_date(self):
        from geode_graph import TemporalMetadataRetriever
        from llama_index.core.graph_stores import SimplePropertyGraphStore
        from llama_index.core.graph_stores.types import ChunkNode

        graph = SimplePropertyGraphStore()
        graph.upsert_nodes([
            ChunkNode(id_="nov", text="2026年11月22日团队会议讨论数据库优化及交付问题，并记录决定。",
                      properties={"file_name": "nov.md"}),
            ChunkNode(id_="dec", text="2026年12月22日团队会议讨论数据库优化及交付问题，并记录决定。",
                      properties={"file_name": "dec.md"}),
        ])
        result = TemporalMetadataRetriever(graph).retrieve("2026年11月22日会议")
        self.assertTrue(result)
        self.assertEqual(result[0].node_id, "nov")
        self.assertEqual(result[0].metadata["file_name"], "nov.md")

    def test_temporal_retriever_prefers_same_day_across_month_spellings(self):
        from geode_graph import TemporalMetadataRetriever
        from llama_index.core.graph_stores import SimplePropertyGraphStore
        from llama_index.core.graph_stores.types import ChunkNode

        graph = SimplePropertyGraphStore()
        graph.upsert_nodes([
            ChunkNode(id_="wrong-day", text="2026年十一月23日青岚项目会议记录，决定采用绿色部署方案。"),
            ChunkNode(id_="month-only", text="2026年十一月青岚项目会议记录，决定稍后讨论发布计划。"),
            ChunkNode(id_="right-day", text="2026年11月22日青岚项目会议记录，决定采用蓝色部署方案。"),
            ChunkNode(id_="wrong-year", text="2025年十一月22日青岚项目会议记录，决定暂缓部署。"),
        ])
        retriever = TemporalMetadataRetriever(graph)
        cases = {
            "青岚项目2026年十一月22日会议": "right-day",
            "青岚项目2026年11月22日会议": "right-day",
            "青岚项目2026年11月23日会议": "wrong-day",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(retriever.retrieve(query)[0].node_id, expected)
        month_results = retriever.retrieve("2026年十一月的会议")
        self.assertEqual({hit.node_id for hit in month_results[:3]}, {"month-only", "right-day", "wrong-day"})


if __name__ == "__main__":
    unittest.main()
