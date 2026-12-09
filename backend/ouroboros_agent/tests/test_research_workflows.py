"""Focused regression tests for the multi-user research workbenches."""

import os
import shutil
import tempfile
import unittest
import uuid


class ResearchWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp(prefix="drugminer-tests-")
        os.environ["DRUGMINER_DATA_DIR"] = cls.temp_dir
        os.environ["DRUGMINER_DB_PATH"] = os.path.join(cls.temp_dir, "drugminer.sqlite3")

        from ouroboros_agent.core import auth_storage

        auth_storage._INITIALIZED = False
        auth_storage.init_db()
        cls.user_id = str(uuid.uuid4())
        with auth_storage.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO users (
                    id, email, name, password_hash, role, is_verified,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'user', 1, ?, ?)
                """,
                (
                    cls.user_id,
                    "research-test@example.com",
                    "Research Test",
                    "not-used",
                    auth_storage.now_iso(),
                    auth_storage.now_iso(),
                ),
            )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_idempotent_messages_preserve_structured_metadata(self):
        from ouroboros_agent.core.conversation_store import (
            append_message,
            ensure_conversation,
            get_conversation,
        )

        conversation_id = str(uuid.uuid4())
        ensure_conversation(conversation_id, self.user_id)
        first = append_message(
            conversation_id,
            "user",
            "Find EGFR evidence",
            client_message_id="turn-1",
        )
        replay = append_message(
            conversation_id,
            "user",
            "Find EGFR evidence",
            client_message_id="turn-1",
        )
        self.assertEqual(first["id"], replay["id"])

        citation = {
            "citation_id": "PMID:123",
            "title": "Example",
            "url": "https://europepmc.org/article/MED/123",
        }
        assistant = append_message(
            conversation_id,
            "assistant",
            "Evidence [[PMID:123]]",
            metadata={"citations": [citation], "artifacts": [], "tool_trace": []},
            client_message_id="turn-1",
        )
        loaded = get_conversation(conversation_id)
        self.assertEqual(len(loaded["messages"]), 2)
        self.assertEqual(assistant["citations"][0]["citation_id"], "PMID:123")
        self.assertEqual(loaded["messages"][1]["citations"], [citation])

    def test_owned_attachment_can_be_inspected_without_prompt_inlining(self):
        from ouroboros_agent.core.attachment_storage import attachment_storage
        from ouroboros_agent.core.conversation_store import ensure_conversation
        from ouroboros_agent.core.data_processing import inspect_dataset
        from ouroboros_agent.tools.tooling import ExecutionContext

        conversation_id = str(uuid.uuid4())
        ensure_conversation(conversation_id, self.user_id)
        record = attachment_storage.store_bytes(
            user_id=self.user_id,
            filename="molecules.csv",
            content=b"SMILES,Label\nCCO,1\ninvalid,0\n",
            content_type="text/csv",
        )
        attachment_storage.bind_to_conversation([record.id], conversation_id, self.user_id)
        result = inspect_dataset(
            record.id,
            ExecutionContext(
                user_id=self.user_id,
                conversation_id=conversation_id,
                attachment_ids=(record.id,),
            ),
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.data["rows"], 2)
        self.assertIn("SMILES", [column["name"] for column in result.data["columns"]])

    def test_scientific_tool_schemas_are_registered(self):
        from ouroboros_agent.tools.openai_tools import get_openai_tools

        names = {item["function"]["name"] for item in get_openai_tools()}
        self.assertTrue({
            "search_literature",
            "get_literature_article",
            "inspect_dataset",
            "clean_molecule_dataset",
            "plot_dataset",
        }.issubset(names))

    def test_agent_argument_telemetry_is_schema_aware_and_redacted(self):
        from ouroboros_agent.agent.react_agent import ReActAgent

        agent = ReActAgent.__new__(ReActAgent)
        agent.evaluation_mode = True
        agent.tools = [{
            "type": "function",
            "function": {
                "name": "inspect_dataset",
                "parameters": {
                    "type": "object",
                    "properties": {"attachment_id": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["attachment_id"],
                },
            },
        }]
        valid = agent._argument_telemetry("inspect_dataset", '{"attachment_id":"ATT-1","content":"private"}')
        invalid = agent._argument_telemetry("inspect_dataset", '{"unexpected":true}')
        wrong_type = agent._argument_telemetry("inspect_dataset", '{"attachment_id":42}')
        self.assertTrue(valid["arguments_valid"])
        self.assertEqual(valid["arguments"]["content"], "[REDACTED]")
        self.assertFalse(invalid["arguments_valid"])
        self.assertEqual(invalid["missing_arguments"], ["attachment_id"])
        self.assertEqual(invalid["unknown_arguments"], ["unexpected"])
        self.assertFalse(wrong_type["arguments_valid"])
        self.assertEqual(wrong_type["schema_errors"], ["attachment_id must be string"])

    def test_literature_normalization_accepts_missing_journal_info(self):
        from ouroboros_agent.core.literature import LiteratureService

        record = LiteratureService()._normalize({
            "pmid": "123",
            "title": "A test article",
            "journalInfo": None,
        })
        self.assertEqual(record["citation_id"], "PMID:123")
        self.assertIsNone(record["publication_date"])

    def test_evaluation_jsonl_output_requires_explicit_resume_or_overwrite(self):
        from pathlib import Path

        from evaluation.contracts import prepare_jsonl_output, write_jsonl

        path = Path(self.temp_dir) / "benchmark.jsonl"
        write_jsonl(path, [{"run_id": "one"}])
        with self.assertRaises(FileExistsError):
            prepare_jsonl_output(path, resume=False, overwrite=False)
        self.assertEqual(prepare_jsonl_output(path, resume=True, overwrite=False), [{"run_id": "one"}])
        self.assertEqual(prepare_jsonl_output(path, resume=False, overwrite=True), [])
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
