import json
import re

import networkx as nx


class GraphSearch:

    CITATION_PATTERNS = [
        re.compile(
            r"(?<!\d)(\d{4})\s*(SCC|SCR|JT)"
            r"\s*(?:\(\s*(\d+)\s*\)|(\d+))?"
            r"\s*(\d+)(?!\d)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?<!\d)(\d{4})\s*AIR\s*"
            r"(?:SC\s*)?(\d+)(?!\d)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\[\s*(\d{4})\s*\]\s*(\d+)"
            r"\s*(SCC|SCR|JT)\s*(\d+)(?!\d)",
            re.IGNORECASE,
        ),
    ]

    def __init__(self, corpus_path):

        self.graph = nx.DiGraph()
        self.documents = {}

        print("Loading legal graph...")

        with open(corpus_path, encoding="utf-8") as file:
            for line in file:
                doc = json.loads(line)
                doc_id = doc["document_id"]

                self.documents[doc_id] = doc

                self.graph.add_node(
                    doc_id,
                    title=doc.get("title"),
                    family=doc.get("case_family_id"),
                )

        self.build_edges()

        print(
            f"Graph: {self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges"
        )

    @classmethod
    def extract_citations(cls, text):

        citations = set()

        for index, pattern in enumerate(cls.CITATION_PATTERNS):

            for match in pattern.finditer(text or ""):

                groups = match.groups()

                if index == 0:
                    year, reporter, vol1, vol2, page = groups
                    volume = vol1 or vol2 or ""

                elif index == 1:
                    year, page = groups
                    reporter = "AIR"
                    volume = ""

                else:
                    year, volume, reporter, page = groups

                citation = (
                    f"{year} {reporter.upper()} "
                    f"{volume} {page}"
                ).split()

                citations.add(" ".join(citation))

        return citations

    def build_edges(self):

        citation_map = {}

        for doc_id, doc in self.documents.items():

            raw = doc.get("citations", "")

            if isinstance(raw, list):
                raw = ", ".join(raw)

            for citation in self.extract_citations(raw):

                citation_map.setdefault(
                    citation, set()
                ).add(doc_id)

        for source_id, doc in self.documents.items():

            source_citations = self.extract_citations(
                doc.get("text", "")
            )

            for citation in source_citations:

                targets = citation_map.get(citation, set())

                # Skip ambiguous citations.
                if len(targets) != 1:
                    continue

                target_id = next(iter(targets))

                if source_id == target_id:
                    continue

                if self.graph.has_edge(source_id, target_id):
                    continue

                self.graph.add_edge(
                    source_id,
                    target_id,
                    relation="cites",
                    citation=citation,
                )

    def related_cases(self, document_id, top_k=5):

        if document_id not in self.graph:
            return []

        results = []

        for target_id in self.graph.successors(document_id):

            doc = self.documents[target_id]

            results.append({
                "document_id": target_id,
                "title": doc.get("title"),
                "case_family_id": doc.get("case_family_id"),
                "relation": "cites",
            })

        for source_id in self.graph.predecessors(document_id):

            doc = self.documents[source_id]

            results.append({
                "document_id": source_id,
                "title": doc.get("title"),
                "case_family_id": doc.get("case_family_id"),
                "relation": "cited_by",
            })

        return results[:top_k]
