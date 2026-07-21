import json
def parse_tool_output(tool_output):
    if isinstance(tool_output, str):
        return json.loads(tool_output)

    return tool_output