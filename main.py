from argus import Agent, EverMindMemory
from argus.config import Config
from argus.llm.openai import OpenAIClient
from argus.tools.shell import ShellTool

cfg = Config()

llm = OpenAIClient(
    model=cfg.llm.model,
    api_key=cfg.llm.api_key,
    base_url=cfg.llm.base_url,
)

memory = None
if cfg.agent.enable_memory:
    memory = EverMindMemory(
        user_id=cfg.memory.user_id,
        base_url=cfg.memory.base_url,
        api_key=cfg.memory.api_key,
        retrieve_method=cfg.memory.retrieve_method,
        top_k=cfg.memory.top_k,
    )

agent = Agent(
    llm=llm,
    tools=[ShellTool(cfg.shell.docker_image, workdir=cfg.shell.workdir)],
    system_prompt=cfg.agent.system_prompt,
    max_steps=cfg.agent.max_steps,
    log_dir=cfg.agent.log_dir,
    memory=memory,
)

result = agent.run("Tell me about this project")
print(result)
