import asyncio
import os
from contextlib import AsyncExitStack
from typing import Optional
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI
import json

# Configuration
# ชี้ไปที่ vLLM ที่เรารันไว้
VLLM_API_KEY = "EMPTY" 
VLLM_API_BASE = "http://localhost:8001/v1"
MODEL_NAME = "casperhansen/deepseek-r1-distill-qwen-32b-awq"

# Path to our MCP Server script
MCP_SERVER_SCRIPT = "/home/tigers12/vllm/mcp_server/server.py"

class MCPChatbot:
    def __init__(self):
        self.openai = AsyncOpenAI(api_key=VLLM_API_KEY, base_url=VLLM_API_BASE)
        self.exit_stack = AsyncExitStack()
        self.session: Optional[ClientSession] = None

    async def connect_mcp(self):
        """Start the MCP server and connect to it."""
        server_params = StdioServerParameters(
            command="python3",
            args=[MCP_SERVER_SCRIPT],
            env=os.environ.copy() # Pass current env
        )
        
        # Connect via stdio
        read_stream, write_stream = await self.exit_stack.enter_async_context(stdio_client(server_params))
        self.session = await self.exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
        await self.session.initialize()
        print("✅ Connected to MCP Server (Qdrant)")

    async def list_tools(self):
        """List available tools from MCP server to convert to OpenAI schema."""
        if not self.session:
            return []
        
        result = await self.session.list_tools()
        tools_schema = []
        
        for tool in result.tools:
            tools_schema.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema
                }
            })
        return tools_schema

    async def call_tool(self, tool_name, arguments):
        """Execute tool on MCP server."""
        print(f"🛠️  Calling Tool: {tool_name} with args: {arguments}")
        result = await self.session.call_tool(tool_name, arguments)
        # Extract text content from result
        return result.content[0].text

    async def chat_loop(self):
        """Main chat loop with manual tool calling."""
        
        # 1. Get Tools to inject into System Prompt
        tools_schema = await self.list_tools()
        tools_desc = json.dumps(tools_schema, indent=2, ensure_ascii=False)

        system_prompt = f"""You are an intelligent Academic Advisor AI for a University.

<b>Your Logic & Personality:</b>
1. **Deep Thinking**: Before answering, you must analyze the student's request step-by-step.
2. **Qdrant Knowledge**: You possess a knowledge base. ALWAYS use `search_documents` to find info.
3. **Thai Language**: Respond in helpful, professional, but friendly Thai.

<b>Tool Usage Instructions:</b>
You have access to the following tools:
{tools_desc}

If you need to use a tool, you MUST reply ONLY with a JSON object in this format:
{{
  "tool": "tool_name",
  "arguments": {{ "arg_name": "value" }}
}}

If no tool is needed, just reply normally.
"""

        messages = [
            {"role": "system", "content": system_prompt}
        ]
        
        print(f"\n🚀 Chatbot started (Manual Tool Mode). Type 'exit' to quit.\n")
        
        while True:
            try:
                user_input = input("\nYou: ")
                if user_input.lower() in ["exit", "quit"]:
                    break
                    
                messages.append({"role": "user", "content": user_input})
                
                # 1. Call LLM (Plain Text Mode)
                response = await self.openai.chat.completions.create(
                    model=MODEL_NAME,
                    messages=messages,
                    temperature=0.6,
                    max_tokens=2048
                    # NO tools=... passed here!
                )
                
                content = response.choices[0].message.content
                # print(f"🤖 Raw Output: {content}") # Debug

                # 2. Check for Manual JSON Tool Call
                tool_executed = False
                try:
                    # Find JSON block
                    json_start = content.find('{')
                    json_end = content.rfind('}') + 1
                    
                    if json_start != -1 and json_end != -1:
                        potential_json = content[json_start:json_end]
                        tool_call = json.loads(potential_json)
                        
                        if "tool" in tool_call and "arguments" in tool_call:
                            tool_name = tool_call["tool"]
                            tool_args = tool_call["arguments"]
                            
                            print(f"🛠️  Executing Tool: {tool_name}...")
                            tool_result = await self.call_tool(tool_name, tool_args)
                            
                            # Add Tool execution to history
                            messages.append({"role": "assistant", "content": potential_json})
                            messages.append({"role": "user", "content": f"Tool Result: {tool_result}\n\nNow answer based on this result."})
                            
                            # 3. Call LLM Again with result
                            final_response = await self.openai.chat.completions.create(
                                model=MODEL_NAME,
                                messages=messages,
                                temperature=0.7
                            )
                            print(f"Advisor: {final_response.choices[0].message.content}")
                            messages.append(final_response.choices[0].message)
                            tool_executed = True
                
                except json.JSONDecodeError:
                    pass
                except Exception as e:
                    print(f"Tool Error: {e}")

                if not tool_executed:
                    print(f"Advisor: {content}")
                    messages.append(response.choices[0].message)

            except Exception as e:
                print(f"Error calling LLM: {e}")
                continue

    async def run(self):
        await self.connect_mcp()
        await self.chat_loop()

if __name__ == "__main__":
    bot = MCPChatbot()
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        print("\nGoodbye!")
