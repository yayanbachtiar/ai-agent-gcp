"""Intent classification + routing tests (English and Indonesian)."""

from agent.intent import classify_intent, detect_language, route_intent


def test_action_requests():
    assert classify_intent("please restart the api service") == "action_request"
    assert classify_intent("Can you deploy to production?") == "action_request"
    assert classify_intent("tolong restart api-nya") == "action_request"
    assert classify_intent("Fix the login bug") == "action_request"
    assert classify_intent("rollback the last deploy") == "action_request"


def test_status_checks():
    assert classify_intent("Is the API up?") == "status_check"
    assert classify_intent("What is the status of the web app?") == "status_check"
    assert classify_intent("The site is down") == "status_check"
    assert classify_intent("cek log error terbaru") == "status_check"
    assert classify_intent("health check please") == "status_check"


def test_questions():
    assert classify_intent("How do I cancel a booking?") == "question"
    assert classify_intent("Bagaimana cara membatalkan booking?") == "question"
    assert classify_intent("Apa itu slot booking?") == "question"


def test_greeting_and_other():
    assert classify_intent("Hi") == "greeting"
    assert classify_intent("Selamat pagi") == "greeting"
    assert (
        classify_intent(
            "mas aku ada build assistant bisa mention dia kalo misal tanya fitur, atau ada bug ya disini"
        )
        == "greeting"
    )
    assert classify_intent("Thanks, that helped") == "other"
    assert classify_intent("") == "other"


def test_action_beats_status_when_both_match():
    # "restart the api, it is down" is an action request, not a status check.
    assert classify_intent("The API is down, please restart it") == "action_request"


def test_routing_gives_the_right_tools():
    action_route = route_intent("action_request")
    assert "propose_restart" in action_route["tools"]
    assert "propose_deploy" in action_route["tools"]
    assert action_route["fast_path"] is None  # never auto-executes

    status_route = route_intent("status_check")
    assert status_route["fast_path"] == "healthcheck"
    assert "propose_deploy" not in status_route["tools"]

    question_route = route_intent("question")
    assert question_route["fast_path"] == "answer_from_docs"
    assert "propose_restart" not in question_route["tools"]

    assert route_intent("nonsense")["fast_path"] is None


def test_reminder_beats_action_keywords():
    assert (
        classify_intent(
            "di mari ya mas please remind me to fixing employee app issuesinclude update profile"
        )
        == "reminder"
    )
    assert classify_intent("tolong ingetin saya besok update profile employee app") == "reminder"
    assert classify_intent("set a reminder to check deployment logs") == "reminder"
    route = route_intent("reminder")
    assert route["fast_path"] is None
    assert "create_reminder" in route["tools"]
    assert "log_task" in route["tools"]


def test_language_detection():
    assert detect_language("Bagaimana cara restart API?") == "id"
    assert detect_language("How do I restart the API?") == "en"
    assert detect_language("tolong cek status") == "id"
    assert detect_language("di mari ya mas please remind me") == "id"
