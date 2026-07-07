import argparse
import json
import os
import subprocess
import sys

from openai import OpenAI
from openai.types.chat import ChatCompletionFunctionToolParam

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

if not API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY is not set")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

TOOLS: list[ChatCompletionFunctionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read",
                    }
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file, creating it (and any parent directories) if needed, or overwriting it if it already exists",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to write",
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file",
                    },
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute",
                    }
                },
            },
        },
    },
]


def call_llm(messages):
    return client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=messages,
        tools=TOOLS,
    )


def execute_tool(tool_call):
    if tool_call.type == "function":
        function_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)

        if function_name == "Read":
            with open(arguments["file_path"]) as f:
                return f.read()
        elif function_name == "Write":
            file_path = arguments["file_path"]
            dir_name = os.path.dirname(file_path)
            if dir_name:
                os.makedirs(dir_name, exist_ok=True)
            with open(file_path, "w") as f:
                f.write(arguments["content"])
            return f"File written successfully to {file_path}"
        elif function_name == "Bash":
            result = subprocess.run(
                arguments["command"],
                shell=True,
                capture_output=True,
                text=True,
            )
            return result.stdout + result.stderr
        else:
            raise RuntimeError(f"Unknown function: {function_name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    messages = [{"role": "user", "content": args.p}]

    while True:
        chat = call_llm(messages)

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message
        assistant_message = {"role": message.role, "content": message.content}
        if message.tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
                for tool_call in message.tool_calls
                if tool_call.type == "function"
            ]
        messages.append(assistant_message)
        print(json.dumps(messages, indent=2), file=sys.stderr)

        if message.tool_calls and len(message.tool_calls) > 0:
            for tool_call in message.tool_calls:
                if tool_call.type == "function":
                    print(
                        f"tool_call: {tool_call.function.name}({tool_call.function.arguments})",
                        file=sys.stderr,
                    )
                result = execute_tool(tool_call)
                print(f"tool result: {result}", file=sys.stderr)
                if result is not None:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        }
                    )
        else:
            print(message.content)
            break

        print("---", file=sys.stderr)


if __name__ == "__main__":
    main()
