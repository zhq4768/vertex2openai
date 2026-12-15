"""Protocol fingerprints for TwinTail 5.5.4. Never treat arbitrary client tools as text."""

TOOL = "submit_story_output"
DESCRIPTION = ("Emit the entire reply inside this tool. Place every part of the answer in the "
               "response field and do not write plain assistant text outside this tool call.")
FIELD_DESCRIPTION = "Complete reply text following all requested tags and structure."


def is_reply(tool):
    if not isinstance(tool, dict) or tool.get("name") != TOOL or tool.get("description") != DESCRIPTION:
        return False
    schema = tool.get("parameters") or tool.get("parameters_json_schema")
    if not isinstance(schema, dict) or str(schema.get("type")).lower() != "object":
        return False
    props = schema.get("properties")
    if not isinstance(props, dict) or set(props) != {"response"} or schema.get("required") != ["response"]:
        return False
    field = props["response"]
    return (isinstance(field, dict) and str(field.get("type")).lower() == "string"
            and field.get("description") == FIELD_DESCRIPTION)


def plain_staging(request):
    # Only match the paired system/user envelope, never a stray tag in quoted prose.
    def read(item, key):
        return item.get(key) if isinstance(item, dict) else getattr(item, key, None)

    def has(message, marker):
        content = read(message, "content")
        if isinstance(content, str):
            return marker in content
        return isinstance(content, list) and any(
            isinstance(read(part, "text"), str) and marker in read(part, "text")
            for part in content)

    messages = getattr(request, "messages", None) or []
    last_user = next((m for m in reversed(messages) if read(m, "role") == "user"), None)
    return bool(last_user and has(last_user, "[Curtain Staging:") and any(
        read(m, "role") == "system" and has(m, "<xml_curtain_staging_contract>")
        for m in messages))
