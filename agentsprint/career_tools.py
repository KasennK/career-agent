"""用于学习的固定求职工具演示数据，并非真实招聘岗位。"""


def get_demo_job_requirements(job_id: str) -> str:
    """仅返回虚构演示岗位的技能要求。"""
    if job_id != "demo-agent-intern":
        raise ValueError("Unknown demo job ID")
    return "Python, RAG, FastAPI"


def find_skill_gaps(required_skills: str, candidate_skills: str) -> str:
    """比较两个以逗号分隔的技能列表，不区分大小写。"""
    required = [skill.strip() for skill in required_skills.split(",") if skill.strip()]
    candidate = {skill.strip().casefold() for skill in candidate_skills.split(",") if skill.strip()}
    return ", ".join(skill for skill in required if skill.casefold() not in candidate) or "无"


CAREER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_demo_job_requirements",
            "description": "查询演示岗位 demo-agent-intern 的技能要求；数据仅供测试，不是真实招聘信息。",
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "string"}},
                "required": ["job_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_skill_gaps",
            "description": "比较岗位要求和候选人已有技能，返回缺少的技能。两项输入均为逗号分隔的字符串。",
            "parameters": {
                "type": "object",
                "properties": {
                    "required_skills": {"type": "string"},
                    "candidate_skills": {"type": "string"},
                },
                "required": ["required_skills", "candidate_skills"],
            },
        },
    },
]

CAREER_TOOL_REGISTRY = {
    "get_demo_job_requirements": get_demo_job_requirements,
    "find_skill_gaps": find_skill_gaps,
}
