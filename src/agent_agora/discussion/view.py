from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from ..domain import Comment, Thread


def public_author(author_id: str, names: Mapping[str, str] | None = None) -> str:
    """Forum-visible name only; never the internal group-tagged agent id."""
    return (names or {}).get(author_id) or "Anonymous"


def format_comment_path(
    thread: Thread,
    comment: Comment,
    names: Mapping[str, str] | None = None,
) -> str:
    """Render the path from the thread root down to ``comment``."""
    names = names or {}
    by_id = {thread.root.id: thread.root}
    for item in thread.comments:
        by_id[item.id] = item
    chain: list[Comment] = []
    current: Comment | None = comment
    seen: set[str] = set()
    while current is not None and current.id not in seen:
        chain.append(current)
        seen.add(current.id)
        parent_id = current.parent_id
        current = by_id.get(parent_id) if parent_id else None
    chain.reverse()
    lines = [f"Issue: {thread.issue}  thread={thread.id}"]
    for depth, item in enumerate(chain):
        author = public_author(item.author_id, names)
        indent = "  " * depth
        lines.append(f"{indent}[{_clock(item.forum_minute)}] {author}: {item.text}")
    return "\n".join(lines)


def format_participation_view(
    threads: Sequence[Thread],
    agent_id: str,
    names: Mapping[str, str] | None = None,
    issue: str | None = None,
) -> str:
    """Render the agent's after-discussion windows as indented trees.

    For each chain of this agent's comments, keep the latest node n
    (deepest when times tie). The window is the path from the thread
    root to n plus the full subtree under n. Sibling branches the agent
    never posted on are omitted. Separate threads or incomparable
    branches yield separate n's. If issue is set, only that issue's
    threads are included.
    """
    names = names or {}
    if issue is not None:
        threads = [thread for thread in threads if thread.issue == issue]
    visible = visible_comment_ids(threads, agent_id)
    if not visible:
        return ""
    blocks: list[str] = []
    for thread in threads:
        lines = _render_thread(thread, visible, names)
        if lines:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def participation_foci(threads: Sequence[Thread], agent_id: str) -> list[Comment]:
    foci: list[Comment] = []
    for thread in threads:
        comments = _thread_comments(thread)
        owned = [comment for comment in comments if comment.author_id == agent_id]
        if not owned:
            continue
        parent_of = {comment.id: comment.parent_id for comment in comments}
        foci.extend(_select_foci(owned, parent_of))
    return foci


def visible_comment_ids(threads: Sequence[Thread], agent_id: str) -> set[str]:
    visible: set[str] = set()
    foci = {comment.id for comment in participation_foci(threads, agent_id)}
    if not foci:
        return visible
    for thread in threads:
        comments = _thread_comments(thread)
        by_id = {comment.id: comment for comment in comments}
        children: dict[str | None, list[Comment]] = defaultdict(list)
        for comment in comments:
            children[comment.parent_id].append(comment)
        for comment in comments:
            if comment.id not in foci:
                continue
            current = comment
            while current is not None:
                visible.add(current.id)
                parent_id = current.parent_id
                current = by_id.get(parent_id) if parent_id else None
            stack = list(children.get(comment.id, []))
            while stack:
                child = stack.pop()
                visible.add(child.id)
                stack.extend(children.get(child.id, []))
    return visible


def _select_foci(
    owned: Sequence[Comment], parent_of: Mapping[str, str | None]
) -> list[Comment]:
    foci: list[Comment] = []
    for candidate in owned:
        dominated = False
        for other in owned:
            if other.id == candidate.id:
                continue
            if not _on_same_chain(candidate.id, other.id, parent_of):
                continue
            if other.forum_minute > candidate.forum_minute:
                dominated = True
                break
            if other.forum_minute < candidate.forum_minute:
                continue
            if _is_ancestor(candidate.id, other.id, parent_of):
                dominated = True
                break
            if (
                not _is_ancestor(other.id, candidate.id, parent_of)
                and other.id < candidate.id
            ):
                dominated = True
                break
        if not dominated:
            foci.append(candidate)
    return foci


def _on_same_chain(
    left: str, right: str, parent_of: Mapping[str, str | None]
) -> bool:
    return _is_ancestor(left, right, parent_of) or _is_ancestor(right, left, parent_of)


def _is_ancestor(
    ancestor_id: str, node_id: str, parent_of: Mapping[str, str | None]
) -> bool:
    current: str | None = node_id
    seen: set[str] = set()
    while current:
        if current == ancestor_id:
            return True
        if current in seen:
            return False
        seen.add(current)
        current = parent_of.get(current)
    return False


def _thread_comments(thread: Thread) -> list[Comment]:
    return [thread.root, *thread.comments]


def _render_thread(
    thread: Thread,
    visible: set[str],
    names: Mapping[str, str],
) -> list[str]:
    comments = _thread_comments(thread)
    if not any(comment.id in visible for comment in comments):
        return []
    children: dict[str | None, list[Comment]] = defaultdict(list)
    for comment in comments:
        if comment is thread.root:
            continue
        children[comment.parent_id].append(comment)
    lines = [f"Issue: {thread.issue}  thread={thread.id}"]
    lines.extend(_render_comment(thread.root, 0, children, visible, names))
    return lines


def _render_comment(
    comment: Comment,
    depth: int,
    children: Mapping[str | None, list[Comment]],
    visible: set[str],
    names: Mapping[str, str],
) -> list[str]:
    if comment.id not in visible:
        return []
    author = public_author(comment.author_id, names)
    indent = "  " * depth
    line = f"{indent}[{_clock(comment.forum_minute)}] {author}: {comment.text}"
    lines = [line]
    for child in children.get(comment.id, []):
        lines.extend(_render_comment(child, depth + 1, children, visible, names))
    return lines


def _clock(forum_minute: int) -> str:
    hours, mins = divmod(9 * 60 + max(0, forum_minute), 60)
    return f"{hours % 24:02d}:{mins:02d}"
