"""任务 06：基于证据的岗位匹配数据结构。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RequirementMatch(BaseModel):
    """对应一条 JD 要求的候选人能力分析。"""

    model_config = ConfigDict(extra="forbid")
    # TODO：定义 requirement、jd_quote、status、candidate_quotes 四个字段。
    # status 只能是 supported、partial、unverified。
    # candidate_quotes 保存候选人资料原文的列表，允许暂无证据时为空。
    requirement: str
    jd_quote: str
    status: Literal["supported", "partial", "unverified"]
    candidate_quotes: list[str]
