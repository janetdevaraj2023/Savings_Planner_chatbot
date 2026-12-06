"""Guard the authentication, masking, and Rasa transport shared by both UIs."""

import io
import json
import unittest
from unittest.mock import patch

from src.member4_rag.pipeline import RasaChatSession


class RasaUIIntegrationTests(unittest.TestCase):
    @patch("src.member4_rag.pipeline.urlopen")
    def test_rejected_login_and_sensitive_messages_stay_local(self, urlopen):
        session = RasaChatSession()
        self.assertFalse(session.login("student@example.com")[0])
        self.assertIn("sign in", session.chat("hello").reply)
        self.assertIsNone(session.tracker_slots())
        self.assertTrue(session.login("student@bits-pilani.ac.in")[0])
        turn = session.chat("Here is my bank statement")
        self.assertEqual(turn.display_text, "[BLOCKED SENSITIVE INPUT]")
        self.assertIn("not allowed", turn.reply)
        session.chat('/create_savings_goal{"amount": 100}')
        urlopen.assert_not_called()

    @patch("src.member4_rag.pipeline.urlopen")
    def test_masked_chat_uses_unique_sender_and_renders_all_rasa_replies(self, urlopen):
        urlopen.return_value = io.BytesIO(b'[{"text":"First reply"},{"text":"Second reply"}]')
        session = RasaChatSession()
        session.login("student@bits-pilani.ac.in")
        other_session = RasaChatSession()
        other_session.login("student@bits-pilani.ac.in")
        self.assertNotEqual(session.sender_id, other_session.sender_id)

        turn = session.chat("Account 1234-5678-9012 has ₹20,000 saved")
        request = urlopen.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/webhooks/rest/webhook"))
        self.assertEqual(json.loads(request.data), {
            "sender": session.sender_id,
            "message": turn.display_text,
        })
        self.assertNotIn("1234-5678-9012", turn.display_text)
        self.assertNotIn(b"@bits-pilani.ac.in", request.data)
        self.assertIn("automatically masked", turn.reply)
        self.assertIn("First reply\n\nSecond reply", turn.reply)

    @patch("src.member4_rag.pipeline.urlopen")
    def test_quit_and_reset_follow_rasa_responses(self, urlopen):
        urlopen.side_effect = [
            io.BytesIO(b'[{"text":"Goodbye"},{"custom":{"session_ended":true}}]'),
            io.BytesIO(b'[{"text":"Reset"},{"custom":{"session_ended":false}}]'),
        ]
        session = RasaChatSession()
        session.login("student@bits-pilani.ac.in")
        self.assertEqual(session.chat("4. Quit").reply, "Goodbye")
        self.assertTrue(session.ended)
        self.assertIn("has ended", session.chat("save 5000").reply)
        self.assertEqual(session.chat("2").reply, "Reset")
        self.assertFalse(session.ended)
        self.assertEqual(
            [json.loads(call.args[0].data)["message"] for call in urlopen.call_args_list],
            ["/goodbye", "/reset_goal"],
        )

    @patch("src.member4_rag.pipeline.urlopen")
    def test_tracker_is_scoped_to_the_current_sender(self, urlopen):
        urlopen.return_value = io.BytesIO(b'{"slots":{"current_savings":0}}')
        session = RasaChatSession()
        session.login("student@bits-pilani.ac.in")
        self.assertEqual(session.tracker_slots(), {"current_savings": 0})
        request = urlopen.call_args.args[0]
        self.assertTrue(request.full_url.endswith(
            f"/conversations/{session.sender_id}/tracker?include_events=NONE"
        ))

    @patch("src.member4_rag.pipeline.urlopen", side_effect=TimeoutError)
    def test_server_error_is_user_readable(self, urlopen):
        session = RasaChatSession()
        session.login("student@bits-pilani.ac.in")
        self.assertIn("Could not reach Rasa", session.greeting())
        self.assertIsNone(session.tracker_slots())
