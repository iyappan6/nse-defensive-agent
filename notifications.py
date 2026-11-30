
def split_message(message, limit=3900):
    """
    Produce one message or at most two messages.
    Never silently discard report information.
    """
    if len(message) <= limit:
        return [message]

    lines = message.splitlines()
    chunks = []
    current = ""

    for line in lines:
        candidate = current + ("\n" if current else "") + line

        if len(candidate) > limit and current:
            chunks.append(current)
            current = line
        else:
            current = candidate

    if current:
        chunks.append(current)

    if len(chunks) > 2:
        # Preserve all content by compacting the report.
        compact = message

        # Split by character only as a last resort.
        chunks = [
            compact[:limit],
            compact[limit:limit * 2],
        ]

        if len(compact) > limit * 2:
            raise ValueError(
                "Report exceeds two-message capacity. "
                "Reduce report detail or use a larger summary."
            )

    return chunks
