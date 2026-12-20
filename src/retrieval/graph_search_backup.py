import json
import re

import networkx as nx


class GraphSearch:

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

    def build_edges(self):

        citation_map = {}

        for doc_id, doc in self.documents.items():

            citations = doc.get("citations", "")

            if isinstance(citations, list):
                citations = ", ".join(citations)

            for citation in re.split(r",\s*", citations or ""):

                citation = citation.strip()

                if len(citation) >= 8:
                    citation_map.setdefault(
                        citation.lower(), set()
                    ).add(doc_id)

        for source_id, doc in self.documents.items():

            text = doc.get("text", "").lower()

            for citation, targets in citation_map.items():

                if citation not in text:
                    continue

                # Ignore ambiguous citation matches.
                if len(targets) != 1:
                    continue

                target_id = next(iter(targets))

                if source_id != target_id:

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