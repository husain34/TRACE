import json
import uuid
import time
import os

from typing import List, Optional, Callable

from ._llm_utils import ChatGPT_API, extract_json
from .vector_db import cosine_similarity

# ── Helpers ───────────────────────────────────────────────────────────────────

_fallback_embedder = None
def _default_embed_fn(text: str) -> List[float]:
    if os.getenv("USE_DEFAULT_EMBEDDER", "").lower() != "true":
        raise RuntimeError(
            "No embedding function provided. Pass embed_fn to CTree(), or set "
            "USE_DEFAULT_EMBEDDER=true to use the local BAAI/bge-base-en-v1.5 fallback."
        )
    global _fallback_embedder
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise RuntimeError("USE_DEFAULT_EMBEDDER=true but 'sentence-transformers' is not installed.")
    
    if _fallback_embedder is None:
        import sys
        print("\n[TRACE] Loading default local embedding model (BAAI/bge-base-en-v1.5)...", file=sys.stderr)
        _fallback_embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")
    
    return _fallback_embedder.encode(text).tolist()


def _safe_int(value, fallback):
    if value is None:
        return fallback
    if isinstance(value, str) and (value.strip().upper() == "N/A" or not value.strip()):
        return fallback
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


# ── Node base ─────────────────────────────────────────────────────────────────

class Node:
    """Base class for tree nodes."""

    def __init__(self, children=None, parent=None):
        self.children: List["Node"] = children or []
        self.parent: Optional["Node"] = parent
        self.created_at: float = time.time()

    @property
    def sub_node_count(self) -> int:
        return len(self.children)

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def to_dict(self) -> dict:
        raise NotImplementedError("Subclasses must implement to_dict()")


# ── MessageNode ───────────────────────────────────────────────────────────────

class MessageNode(Node):
    """Leaf node holding one user/assistant exchange."""

    def __init__(
        self,
        user_message=None,
        assistant_message=None,
        system_message=None,
        message_index: int = 0,
        parent=None,
    ):
        super().__init__(parent=parent)
        self.user_message:      dict = user_message      or {}
        self.assistant_message: dict = assistant_message or {}
        self.system_message:    Optional[dict] = system_message
        self.message_index:     int  = message_index

    def to_dict(self) -> dict:
        result = {
            "type":          "message",
            "message_index": self.message_index,
            "user":          self.user_message.get("content", "")[:200],
            "assistant":     self.assistant_message.get("content", "")[:200],
            "sub_node_count": self.sub_node_count,
        }
        if self.system_message is not None:
            result["system"] = self.system_message.get("content", "")[:200]
        return result

    def __repr__(self):
        u = self.user_message.get("content", "")[:40]
        a = self.assistant_message.get("content", "")[:40]
        return f"MessageNode([{self.message_index}]: U:{u!r}… A:{a!r}…)"


# ── TopicNode ─────────────────────────────────────────────────────────────────

class TopicNode(Node):
    """Internal branch node representing a conversation topic."""

    def __init__(
        self,
        topic_name: str = "",
        summary:    str = "",
        start_index: int = 0,
        end_index:   int = 0,
        parent=None,
    ):
        super().__init__(parent=parent)
        self.topic_name:  str = topic_name
        self.summary:     str = summary
        self.start_index: int = start_index
        self.end_index:   int = end_index
        self.node_id:     str = str(uuid.uuid4())

    def get_message_count(self) -> int:
        if self.is_leaf():
            return self.end_index - self.start_index
        count = 0
        for child in self.children:
            if isinstance(child, MessageNode):
                count += 1
            elif isinstance(child, TopicNode):
                count += child.get_message_count()
        return count

    def to_dict(self) -> dict:
        return {
            "type":          "topic",
            "node_id":       self.node_id,
            "topic_name":    self.topic_name,
            "summary":       self.summary,
            "start_index":   self.start_index,
            "end_index":     self.end_index,
            "sub_node_count": self.sub_node_count,
            "created_at":    self.created_at,
            "children":      [c.to_dict() for c in self.children],
        }

    def __repr__(self):
        return (
            f"TopicNode({self.topic_name!r}, "
            f"[{self.start_index}:{self.end_index}], "
            f"{self.sub_node_count} children)"
        )


# ── CTree ─────────────────────────────────────────────────────────────────────

class CTree:
    """Hierarchical conversation memory tree."""

    def __init__(
        self,
        api_key:      str = None,
        base_url:     str = None,
        model:        str = "gpt-4o-mini",
        auto_save_path: str = None,
        embed_fn:     Optional[Callable[[str], List[float]]] = None,
    ):
        """Create a CTree. Pass embed_fn or set USE_DEFAULT_EMBEDDER=true."""
        self.model          = model
        self.conversation:  List[dict]      = []
        self.auto_save_path: Optional[str]  = auto_save_path
        self._archived_nodes: List[MessageNode] = []
        self.vdb            = None   # inject: VectorDatabase instance
        if embed_fn is not None:
            self.embed_fn = embed_fn
        elif os.getenv("USE_DEFAULT_EMBEDDER", "").lower() == "true":
            self.embed_fn = _default_embed_fn
        else:
            self.embed_fn = None   # inject: callable(text) -> List[float] or None
        self.base_url       = base_url

        # API key resolution
        if api_key:
            self.api_key = api_key
        elif os.getenv("OPENAI_API_KEY"):
            self.api_key = os.getenv("OPENAI_API_KEY")
        else:
            self.api_key = "lm-studio"

        self.root: TopicNode = TopicNode(
            topic_name="ROOT",
            summary="Virtual root node of the conversation tree",
            start_index=0,
            end_index=0,
        )
        self.current_node: TopicNode = self.root

    # ── Ancestry helpers ──────────────────────────────────────────────────────

    def get_ancestors(
        self,
        node,
        include_self: bool = True,
        exclude_root: bool = False,
    ) -> List[TopicNode]:
        """Return ordered ancestor list from root down to node."""
        ancestors = []
        current = node if include_self else node.parent
        while current is not None:
            ancestors.insert(0, current)
            current = current.parent
        if exclude_root:
            ancestors = [n for n in ancestors if n.topic_name != "ROOT"]
        return ancestors

    def _is_frozen_node(self, node) -> bool:
        """True if node is not on the active path."""
        if node is self.current_node:
            return False
        ancestors = self.get_ancestors(self.current_node, include_self=False)
        return node not in ancestors

    # ── Summarisation & VDB upsert ────────────────────────────────────────────

    def _generate_summaries_for_frozen_nodes(self, node=None):
        """LLM-summarise frozen branches and upsert to VDB."""
        if node is None:
            node = self.root
        if isinstance(node, TopicNode):
            if node is not self.root and self._is_frozen_node(node):
                if not node.summary or not node.summary.strip():
                    messages = self.conversation[node.start_index : node.end_index]
                    if messages:
                        node.summary = self._llm_summarize(messages, node.topic_name)
                        self._upsert_node_to_vdb(node)
        if hasattr(node, "children"):
            for child in node.children:
                self._generate_summaries_for_frozen_nodes(child)

    def _upsert_node_to_vdb(self, node, depth=None):
        """Embed node summary and upsert into VDB topic table."""
        if self.vdb is None or self.embed_fn is None:
            return
        if not node.summary or not node.node_id:
            return
        try:
            embedding = self.embed_fn(node.summary)
            self.vdb.upsert_topic_summary(
                node_id     = node.node_id,
                topic_name  = node.topic_name,
                summary     = node.summary,
                embedding   = embedding,
                start_index = node.start_index,
                end_index   = node.end_index,
                depth       = depth,
            )
        except Exception as e:
            import sys
            print(f"[TRACE] \u26a0 VDB upsert failed for node '{node.topic_name}': {e}", file=sys.stderr)

    def _upsert_active_node_to_vdb(self):
        """Upsert the active node into VDB."""
        node = self.current_node
        if node is None or node is self.root:
            return
        if self.vdb is None or self.embed_fn is None:
            return
        # Use the existing summary if available, otherwise fall back to the
        # topic name so we always have something to embed.
        text = (node.summary or node.topic_name or "").strip()
        if not text:
            return
        try:
            embedding = self.embed_fn(text)
            self.vdb.upsert_topic_summary(
                node_id     = node.node_id,
                topic_name  = node.topic_name,
                summary     = text,
                embedding   = embedding,
                start_index = node.start_index,
                end_index   = node.end_index,
                depth       = None,
            )
        except Exception as e:
            import sys
            print(f"[TRACE] \u26a0 Active node VDB upsert failed for '{node.topic_name}': {e}", file=sys.stderr)

    # ── Public: add exchange ──────────────────────────────────────────────────

    def add(self, messages: List[dict]):
        """Ingest one user/assistant exchange into the tree."""
        system_msg = assistant_msg = user_msg = None
        for m in messages:
            role = m.get("role")
            if role == "system":
                system_msg = m
            elif role == "user":
                user_msg = m
            elif role == "assistant":
                assistant_msg = m

        if not user_msg or not assistant_msg:
            raise ValueError("Each exchange must contain a 'user' and 'assistant' message.")

        msg_dict = {
            "system":    system_msg,
            "user":      user_msg,
            "assistant": assistant_msg,
            "index":     len(self.conversation),
        }

        for msg in messages:
            self.conversation.append(msg)

        if len(self.root.children) == 0:
            self._initialize_first_topic_with_message(msg_dict)
        else:
            self._add_message(msg_dict)

        if self.vdb:
            from .vector_db import ConversationVector
            import uuid
            
            ancestors = self.get_ancestors(self.current_node, include_self=True, exclude_root=False)
            thread_path = " → ".join([n.topic_name for n in ancestors]) if ancestors else "ROOT"
            
            start_idx = msg_dict["index"]
            for i, msg in enumerate(messages):
                role = msg.get("role", "")
                text = msg.get("content", "")
                if text is None:
                    import sys
                    print(
                        f"[TRACE] ⚠ Message at index {start_idx + i} has None content "
                        f"(role={role}); skipping embedding.",
                        file=sys.stderr,
                    )
                    continue
                if not isinstance(text, str) or not text.strip():
                    continue
                
                try:
                    embed_vec = self.embed_fn(text)
                    c_vec = ConversationVector(
                        message_id=str(uuid.uuid4()),
                        message_index=start_idx + i,
                        role=role,
                        text=text,
                        embedding=embed_vec,
                        timestamp=time.time(),
                        thread_path=thread_path
                    )
                    self.vdb.add_conversation_message(c_vec)
                except Exception as e:
                    import sys
                    print(
                        f"[TRACE] ⚠ Embedding failed for message index {start_idx + i}: {e}",
                        file=sys.stderr,
                    )

        # Always keep the active node indexed in the VDB so surgical retrieval
        # can surface the current topic even before it is frozen & summarised.
        self._upsert_active_node_to_vdb()

        if self.auto_save_path:
            self.save(self.auto_save_path, save_conversation=True)

    # ── Internal: topic routing ───────────────────────────────────────────────

    def _initialize_first_topic_with_message(self, msg_dict):
        """Create the first topic from the first exchange."""
        topic_name = self._llm_generate_topic_from_message(
            msg_dict["user"], msg_dict["assistant"], system_msg=msg_dict["system"]
        )
        msg_count = 3 if msg_dict["system"] else 2
        first_topic = TopicNode(
            topic_name=topic_name,
            start_index=0,
            end_index=msg_count,
            parent=self.root,
        )
        msg_node = MessageNode(
            user_message      = msg_dict["user"],
            assistant_message = msg_dict["assistant"],
            system_message    = msg_dict["system"],
            message_index     = msg_dict["index"],
            parent            = first_topic,
        )
        first_topic.children.append(msg_node)
        self.root.children.append(first_topic)
        self.root.end_index = msg_count
        self.current_node   = first_topic
        # The first topic lives on the active path, so _generate_summaries
        # will never freeze-summarise it.  Give it a summary now so it is
        # searchable by topic.
        self._summarize_and_index(first_topic)

    def _add_message(self, msg_dict):
        """Append message to the assigned topic."""
        target_topic = self._assign_topic_for_message(
            msg_dict["user"], msg_dict["assistant"], msg_dict["system"]
        )
        msg_node = MessageNode(
            user_message      = msg_dict["user"],
            assistant_message = msg_dict["assistant"],
            system_message    = msg_dict["system"],
            message_index     = msg_dict["index"],
            parent            = target_topic,
        )
        target_topic.children.append(msg_node)
        target_topic.end_index = len(self.conversation)
        self.current_node      = target_topic

    def _assign_topic_for_message(self, user_msg, assistant_msg, system_msg=None):
        """Classify exchange and pick a parent topic."""
        candidate_nodes = self.get_ancestors(
            self.current_node, include_self=True, exclude_root=False
        )
        if not candidate_nodes:
            return self._create_new_topic_for_message(
                user_msg, assistant_msg, self.root, "", system_msg
            )
        classification = self._llm_classify_message_exchange(
            user_msg, assistant_msg, candidate_nodes, system_msg
        )
        topic_name = classification.get("new_topic_name", "")
        belongs_to_current = classification.get("belongs_to_current", True)
        if isinstance(belongs_to_current, str):
            belongs_to_current = belongs_to_current.strip().lower() not in (
                "false", "0", "no", "none", ""
            )
        if belongs_to_current:
            # Same topic: append the exchange to the current topic node.
            # Do NOT create a new child TopicNode — that was the depth-overflow bug.
            return candidate_nodes[-1]
        parent_index = classification.get("new_topic_parent_index", len(candidate_nodes) - 1)
        if not isinstance(parent_index, int):
            # "N/A", None, or any non-int value means "no parent preference" → root.
            parent_index = 0
        parent_index = max(0, min(parent_index, len(candidate_nodes) - 1))
        parent_node  = candidate_nodes[parent_index]
        return self._create_new_topic_for_message(
            user_msg, assistant_msg, parent_node, topic_name, system_msg
        )

    def _create_new_topic_for_message(
        self, user_msg, assistant_msg, parent, topic_name="", system_msg=None
    ):
        """Create a new topic node under parent."""
        if not topic_name or not topic_name.strip():
            topic_name = self._llm_generate_topic_from_message(
                user_msg, assistant_msg, parent=parent, system_msg=system_msg
            )
        msg_count = 3 if system_msg else 2
        new_topic = TopicNode(
            topic_name  = topic_name,
            start_index = len(self.conversation) - msg_count,
            end_index   = len(self.conversation),
            parent      = parent,
        )
        parent.children.append(new_topic)
        # Summarise the parent so an active-path topic is searchable even
        # before it is frozen (only frozen nodes get lazy summaries).
        if parent is not self.root:
            self._summarize_and_index(parent)
        # Also index the new topic itself so it is searchable by content,
        # not just by its topic name.
        self._summarize_and_index(new_topic)
        return new_topic

    def _summarize_and_index(self, node):
        """Summarise node if missing and upsert its vector."""
        if self.vdb is None or self.embed_fn is None:
            return
        if node.summary and node.summary.strip():
            return
        messages = self.conversation[node.start_index : node.end_index]
        if not messages:
            return
        try:
            node.summary = self._llm_summarize(messages, node.topic_name)
            self._upsert_node_to_vdb(node)
        except Exception:
            pass

    # ── LLM helpers ───────────────────────────────────────────────────────────

    def _llm_generate_topic_from_message(
        self, user_msg, assistant_msg, parent=None, system_msg=None
    ) -> str:
        """Ask LLM for a topic name, with fallback."""
        user_content      = user_msg.get("content", "")
        assistant_content = assistant_msg.get("content", "")
        context           = f"\nParent topic: {parent.topic_name}" if (parent and parent.topic_name != "ROOT") else ""
        system_context    = f"\nSystem: {system_msg.get('content', '')}\n" if system_msg else ""
        prompt = (
            f"Given the following conversation exchange, generate a concise topic name "
            f"(2-5 words) that captures its main subject.{context}\n{system_context}\n"
            f"User: {user_content}\nAssistant: {assistant_content}\n\n"
            f"Respond with ONLY the topic name, nothing else."
        )
        try:
            return ChatGPT_API(self.model, prompt, api_key=self.api_key, base_url=self.base_url, temperature=0.3, max_tokens=50).strip()
        except Exception as e:
            print(f"LLM error in topic generation from message: {e}")
            return f"Topic at message {len(self.conversation) // 2}"

    def _llm_summarize(self, messages: List[dict], topic_name: str) -> str:
        """Ask LLM for a 1-2 sentence summary, with fallback."""
        content = "\n\n".join(
            [f"{m.get('role','unknown')}: {m.get('content','')}" for m in messages[:5]]
        )
        prompt  = (
            f"Summarize the following conversation segment about \"{topic_name}\" "
            f"in 1-2 sentences.\n\n{content}\n\nSummary:"
        )
        try:
            return ChatGPT_API(self.model, prompt, api_key=self.api_key, base_url=self.base_url, temperature=0.3, max_tokens=100).strip()
        except Exception as e:
            print(f"LLM error in summarization: {e}")
            return f"Discussion about {topic_name}"

    def _llm_classify_message_exchange(
        self, user_msg, assistant_msg, candidate_nodes, system_msg=None
    ) -> dict:
        """Classify exchange as same topic or new topic."""
        user_content      = user_msg.get("content", "")
        assistant_content = assistant_msg.get("content", "")
        current_node      = candidate_nodes[-1]
        recent_messages   = self.conversation[max(0, current_node.end_index - 6) : current_node.end_index]
        recent_content    = "\n".join(
            [f"- {m.get('role','unknown')}: {m.get('content','')[:150]}" for m in recent_messages[-6:]]
        )
        ancestor_list = "\n".join(
            [f"{i}. {node.topic_name} - {node.summary[:100]}" for i, node in enumerate(candidate_nodes[:-1])]
        )
        system_context = f"System: {system_msg.get('content', '')[:200]}\n" if system_msg else ""
        prompt = (
            f"Decide if this new conversation exchange belongs to the current topic "
            f"or starts a completely new one.\n\n"
            f"**Current Topic:** {current_node.topic_name}\n"
            f"**Topic Summary:** {current_node.summary}\n\n"
            f"**Recent exchanges in current topic:**\n{recent_content}\n\n"
            f"**New exchange:**\n{system_context}"
            f"User: {user_content[:400]}\nAssistant: {assistant_content[:400]}\n\n"
            f"**Available parent nodes (choose one as parent if creating a new topic):**\n{ancestor_list}\n\n"
            f"RULES:\n"
            f"1. If the new exchange is a natural continuation of the current topic, set belongs_to_current=true.\n"
            f"2. If the new exchange introduces a completely different subject, set belongs_to_current=false.\n"
            f"3. CRITICAL: When choosing new_topic_parent_index — if the new topic is completely unrelated "
            f"to all listed ancestors, you MUST choose index 0 (the root/top-level). Only choose a deeper "
            f"ancestor if the new topic is a genuine sub-topic of that ancestor.\n"
            f"4. Do NOT nest an unrelated topic under the current topic just because it is the most recent.\n"
            f"5. ALWAYS provide a concise 'new_topic_name' (2-5 words) that summarizes this specific exchange, regardless of belongs_to_current.\n\n"
            f"Respond ONLY with valid JSON:\n"
            f"{{\"reasoning\": \"brief explanation\", \"belongs_to_current\": true|false, "
            f"\"new_topic_name\": \"name\", \"new_topic_parent_index\": <index or N/A>}}\n\n"
            f"Output ONLY the JSON, no other text."
        )
        try:
            response = ChatGPT_API(self.model, prompt, api_key=self.api_key, base_url=self.base_url, temperature=0.1, max_tokens=200)
            result   = extract_json(response)
            if "new_topic_parent_index" in result:
                raw    = result["new_topic_parent_index"]
                is_na  = raw is None or (isinstance(raw, str) and raw.strip().upper() == "N/A")
                if not is_na:
                    result["new_topic_parent_index"] = min(
                        max(0, _safe_int(raw, len(candidate_nodes) - 1)),
                        len(candidate_nodes) - 1,
                    )
            if "belongs_to_current" not in result:
                result["belongs_to_current"] = True
            return result
        except Exception as e:
            print(f"LLM error in message classification: {e}")
            return {
                "reasoning": "Error in classification, defaulting to current topic",
                "belongs_to_current": True,
                "new_topic_name": "",
                "new_topic_parent_index": len(candidate_nodes) - 1,
            }

    # ── Public utilities ──────────────────────────────────────────────────────

    def generate_summaries(self):
        """Manually trigger lazy summarisation of frozen branches."""
        self._generate_summaries_for_frozen_nodes()

    def print_tree(self, node=None, indent: int = 0, show_messages: bool = False):
        """Pretty-print the tree to stdout."""
        if node is None:
            node = self.root
        prefix = "  " * indent
        if isinstance(node, TopicNode):
            msg_count = node.get_message_count()
            if node is self.root:
                print(f"{prefix}ROOT (sub-nodes: {node.sub_node_count})")
            else:
                print(f"{prefix}├─ {node.topic_name} [{node.start_index}:{node.end_index}] ({msg_count} msgs)")
                if indent < 3:
                    print(f"{prefix}   {node.summary[:100]}")
        elif isinstance(node, MessageNode) and show_messages:
            if node.system_message:
                print(f"{prefix}  └─ Message[{node.message_index}] (3 msgs):")
                print(f"{prefix}     System: {node.system_message.get('content','')[:50]}…")
            else:
                print(f"{prefix}  └─ Message[{node.message_index}] (2 msgs):")
            print(f"{prefix}     User:      {node.user_message.get('content','')[:50]}…")
            print(f"{prefix}     Assistant: {node.assistant_message.get('content','')[:50]}…")
        for child in node.children:
            if isinstance(child, TopicNode) or (isinstance(child, MessageNode) and show_messages):
                self.print_tree(child, indent + 1, show_messages)

    # ── Serialisation ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """Serialise tree to dict."""
        return {
            "total_messages": len(self.conversation),
            "tree":           self.root.to_dict(),
        }

    def save(self, filepath: str, save_conversation: bool = False):
        """Persist tree to JSON."""
        self._generate_summaries_for_frozen_nodes()
        data = self.to_dict()
        if save_conversation:
            data["conversation"] = self.conversation
        if self._archived_nodes:
            data["archived"] = [n.to_dict() for n in self._archived_nodes]
        import tempfile, os
        dirpath = os.path.dirname(os.path.abspath(filepath))
        fd, tmp_path = tempfile.mkstemp(dir=dirpath or ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, filepath)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, filepath: str, api_key: str = None, base_url: str = None, model: str = None, embed_fn: Optional[Callable[[str], List[float]]] = None) -> "CTree":
        """Restore a CTree from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        tree = cls(
            api_key      = api_key,
            base_url     = base_url,
            model        = model or "gpt-4o-mini",
            embed_fn     = embed_fn,
        )
        tree.conversation = data.get("conversation", [])
        tree.root         = tree._reconstruct_node(data["tree"], parent=None)
        tree.current_node = tree._find_current_node(tree.root)
        for arch_data in data.get("archived", []):
            try:
                tree._archived_nodes.append(tree._reconstruct_node(arch_data, parent=None))
            except Exception:
                pass
        return tree

    def _reconstruct_node(self, node_data: dict, parent):
        """Rebuild a node from saved dict."""
        node_type = node_data.get("type", "topic")
        if node_type == "message":
            msg_idx    = node_data.get("message_index", 0)
            user_msg   = assistant_msg = {}
            system_msg = None
            if self.conversation:
                for i in range(max(0, msg_idx - 1), min(len(self.conversation), msg_idx + 4)):
                    if self.conversation[i].get("role") == "user":
                        user_msg = self.conversation[i]
                        if i > 0 and self.conversation[i - 1].get("role") == "system":
                            system_msg = self.conversation[i - 1]
                        if i + 1 < len(self.conversation) and self.conversation[i + 1].get("role") == "assistant":
                            assistant_msg = self.conversation[i + 1]
                        break
            else:
                import warnings
                warnings.warn(
                    "[TRACE] Tree loaded without conversation history (save_conversation=False). "
                    "MessageNode content will be empty. Re-save with save_conversation=True.",
                    stacklevel=2,
                )
            return MessageNode(
                user_message=user_msg, assistant_message=assistant_msg,
                system_message=system_msg, message_index=msg_idx, parent=parent,
            )
        # TopicNode
        node = TopicNode(
            topic_name  = node_data.get("topic_name", ""),
            summary     = node_data.get("summary", ""),
            start_index = node_data.get("start_index", 0),
            end_index   = node_data.get("end_index", 0),
            parent      = parent,
        )
        if "node_id" in node_data:
            node.node_id = node_data["node_id"]
        node.created_at = node_data.get("created_at", node.created_at)
        for child_data in node_data.get("children", []):
            node.children.append(self._reconstruct_node(child_data, parent=node))
        return node

    def _find_current_node(self, node):
        """Find the active topic node from root."""
        if isinstance(node, MessageNode):
            return node.parent if isinstance(node.parent, TopicNode) else self.root
        if not isinstance(node, TopicNode):
            return self.root
        if node.children:
            last = node.children[-1]
            if isinstance(last, MessageNode):
                return node
            if isinstance(last, TopicNode):
                return self._find_current_node(last)
        return node

    # ── Self-healing reorganizer ──────────────────────────────────────────────

    def _build_flat_topic_list(self) -> list:
        """Return all non-root TopicNodes in post-order."""
        result = []
        def _post(node):
            for c in node.children:
                _post(c)
            if isinstance(node, TopicNode) and node is not self.root:
                result.append(node)
        _post(self.root)
        return result

    def _llm_check_relatedness(self, node_a, node_b) -> dict:
        """Ask LLM if two nodes are related enough to merge."""
        hint = "a_into_b means B is older" if node_a.created_at <= node_b.created_at else "b_into_a means A is older"
        prompt = (
            f'Topic A: "{node_a.topic_name}" — {(node_a.summary or "(no summary)")[:200]}\n'
            f'Topic B: "{node_b.topic_name}" — {(node_b.summary or "(no summary)")[:200]}\n\n'
            f"Are these two topics related enough to be grouped under the same parent?\n"
            f"The cosine similarity score already pre-filtered these — lean toward yes unless they are "
            f"clearly different domains (e.g. cooking vs programming).\n"
            f"If yes, merge_direction: \"a_into_b\" = A becomes child of B, \"b_into_a\" = B becomes child of A.\n"
            f"({hint})\n\n"
            f'Reply ONLY with JSON. Keep "reason" under 10 words:\n'
            f'{{"related": true|false, "reason": "short reason", "merge_direction": "a_into_b"|"b_into_a"|"N/A"}}'
        )
        try:
            response = ChatGPT_API(self.model, prompt, api_key=self.api_key, base_url=self.base_url, temperature=0.1, max_tokens=300)
            result   = extract_json(response)
            result.setdefault("related", False)
            result.setdefault("merge_direction", "N/A")
            return result
        except Exception:
            return {"related": False, "reason": "LLM error", "merge_direction": "N/A"}

    def _merge_node_into(self, source: "TopicNode", target: "TopicNode"):
        """Move source under target and re-index its vector."""
        old_parent = source.parent
        if old_parent is None or old_parent is target:
            return
        try:
            old_parent.children.remove(source)
        except ValueError:
            return
        source.parent = target
        target.children.append(source)
        # Re-index the moved node under its new parent so topic search can
        # still find it (its summary already exists).
        if self.vdb is not None:
            try:
                self._upsert_node_to_vdb(source)
            except Exception:
                pass

    def _is_ancestor_of(self, potential_ancestor, node) -> bool:
        """True if potential_ancestor is an ancestor of node."""
        current = node.parent
        while current is not None:
            if current is potential_ancestor:
                return True
            current = current.parent
        return False

    def reorganize(
        self,
        embed_fn=None,
        similarity_threshold: float = 0.55,
        prune_trivial_leaves: bool  = False,
        max_words_per_message: int  = 20,
    ) -> dict:
        """Run one conservative self-healing reorganisation pass."""
        t0      = time.time()
        merged  = pruned = skipped = 0

        # Phase 1 — collect frozen candidates
        all_topics   = self._build_flat_topic_list()
        live_ancestors = set(self.get_ancestors(self.current_node, include_self=True))
        candidates   = [n for n in all_topics if n not in live_ancestors and self._is_frozen_node(n)]

        # Phase 4 — optional leaf pruning (runs even with <2 frozen topics)
        if prune_trivial_leaves:
            for node in self._build_flat_topic_list():
                if node not in live_ancestors and self._is_frozen_node(node):
                    msg_children   = [c for c in node.children if isinstance(c, MessageNode)]
                    topic_children = [c for c in node.children if isinstance(c, TopicNode)]
                    if topic_children:
                        continue
                    parent = node.parent
                    if parent is None or not (parent.summary and parent.summary.strip()):
                        continue
                    for mc in msg_children:
                        u_words = len((mc.user_message.get("content", "") or "").split())
                        a_words = len((mc.assistant_message.get("content", "") or "").split())
                        if u_words < max_words_per_message and a_words < max_words_per_message:
                            self._archived_nodes.append(mc)
                            node.children.remove(mc)
                            # Drop the exchange's vectors so a pruned message
                            # can no longer be surfaced by semantic search.
                            if self.vdb is not None:
                                try:
                                    count = 3 if mc.system_message else 2
                                    self.vdb.delete_conversation_messages(
                                        mc.message_index, count
                                    )
                                except Exception:
                                    pass
                            pruned += 1

        if len(candidates) < 2:
            return {"merged": 0, "pruned": pruned, "skipped": 0, "duration_secs": time.time() - t0}

        # Phase 2 — embed candidates
        self._generate_summaries_for_frozen_nodes()
        _embed     = embed_fn or self.embed_fn
        embeddings = {}
        if _embed:
            for node in candidates:
                text = (node.summary or node.topic_name).strip()
                if not text:
                    for child in node.children:
                        if isinstance(child, MessageNode):
                            u = (child.user_message.get("content") or "").strip()
                            a = (child.assistant_message.get("content") or "").strip()
                            raw = f"{u} {a}".strip()
                            if raw:
                                text = raw[:300]
                                if not node.topic_name:
                                    node.topic_name = self._llm_generate_topic_from_message(
                                        child.user_message, child.assistant_message
                                    )
                                break
                if not text:
                    continue
                try:
                    embeddings[node.node_id] = _embed(text)
                except Exception as e:
                    print(f"  ⚠ Embed error for [{node.topic_name}]: {e}")

        # Phase 3 — find high-similarity pairs and apply axioms
        candidate_pairs = []
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                na, nb = candidates[i], candidates[j]
                if na.node_id not in embeddings or nb.node_id not in embeddings:
                    skipped += 1
                    continue
                sim = cosine_similarity(embeddings[na.node_id], embeddings[nb.node_id])
                if sim < similarity_threshold:
                    continue
                older, newer = (na, nb) if na.created_at <= nb.created_at else (nb, na)
                if self._is_ancestor_of(older, newer) or self._is_ancestor_of(newer, older):
                    skipped += 1
                    continue
                candidate_pairs.append((sim, older, newer))

        candidate_pairs.sort(key=lambda x: x[0], reverse=True)

        already_moved = set()
        for sim, older, newer in candidate_pairs:
            if older.node_id in already_moved or newer.node_id in already_moved:
                skipped += 1
                continue
            if not self._is_frozen_node(older) or not self._is_frozen_node(newer):
                skipped += 1
                continue
            decision = self._llm_check_relatedness(older, newer)
            related = decision.get("related", False)
            if isinstance(related, str):
                related = related.strip().lower() not in (
                    "false", "0", "no", "none", ""
                )
            if not related:
                skipped += 1
                continue
            self._merge_node_into(source=newer, target=older)
            already_moved.add(newer.node_id)
            merged += 1

        return {
            "merged":        merged,
            "pruned":        pruned,
            "skipped":       skipped,
            "duration_secs": time.time() - t0,
        }
