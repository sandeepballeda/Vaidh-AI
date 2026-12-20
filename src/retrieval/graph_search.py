import json
import re

import networkx as nx


class GraphSearch:

    # Examples:
    # 1994 SCC (5) 358
    # 1970 (1) SCR 928
    # [1970]1SCR928
    # 1969 2 SCC 554
    # 1973 AIR 250

    PATTERNS = [
        re.compile(
            r"(?<!\d)\[?(\d{4})\]?\s*"
            r"(SCC|SCR|JT)\s*"
            r"\(\s*(\d+)\s*\)\s*(\d+)(?!\d)",
            re.I,
        ),
        re.compile(
            r"(?<!\d)\[?(\d{4})\]?\s*"
            r"\(?(\d+)\)?\s*"
            r"(SCC|SCR|JT)\s*(\d+)(?!\d)",
            re.I,
        ),
        re.compile(
            r"(?<!\d)(\d{4})\s*AIR\s*"
            r"(?:SUPREME\s+COURT\s*|SC\s*)?"
            r"(\d+)(?!\d)",
            re.I,
        ),
        re.compile(
            r"(?<!\d)AIR\s*(\d{4})\s*"
            r"(?:SUPREME\s+COURT\s*|SC\s*)?"
            r"(\d+)(?!\d)",
            re.I,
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

        for index, pattern in enumerate(cls.PATTERNS):

            for match in pattern.finditer(text or ""):

                if index == 0:
                    year, reporter, volume, page = match.groups()

                elif index == 1:
                    year, volume, reporter, page = match.groups()

                else:
                    year, page = match.groups()
                    reporter = "AIR"
                    volume = ""

                citation = " ".join(
                    part for part in (
                        year,
                        reporter.upper(),
                        volume,
                        page,
                    )
                    if part
                )

                citations.add(citation)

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

            for citation in sorted(source_citations):

                targets = citation_map.get(citation, set())

                # Only accept uniquely resolved citations.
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
