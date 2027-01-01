"""Markdown export for chat turns and their document sources."""


def export_chat_markdown(turns, available_document_ids):
    blocks = ["# Chat history"]
    for turn in turns:
        blocks.extend([f"**You**: {turn['question']}", f"**Assistant**: {turn['answer']}"])
        sources = []
        for source in turn["sources"]:
            label = f"{source['label']} · " if "label" in source else ""
            status = " · Document unavailable" if source["document_id"] not in available_document_ids else ""
            sources.append(f"- {label}{source['filename']} · PDF page {source['page'] + 1}{status}")
        if sources:
            blocks.append("**Sources**\n\n" + "\n".join(sources))
    return "\n\n".join(blocks) + "\n"
