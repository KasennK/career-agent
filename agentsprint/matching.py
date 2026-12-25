"""任务 06：基于证据的岗位匹配数据结构。"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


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

    @model_validator(mode="after")
    def check_evidence(self) -> Self:
        """有证据支持或部分支持必须有非空证据，不允许空白引用。"""
        # TODO：检查 status 和 candidate_quotes 的关系，拒绝空字符串或纯空格引用。
        # 不合法时 raise ValueError，合法时返回 self。
        for quote in self.candidate_quotes:
            if quote.strip() == "":
                raise ValueError("候选人证据不能为空")
        if self.status in ["supported", "partial"] and self.candidate_quotes == []:
            raise ValueError("有证据支持的判断必须提供候选人证据")
        return self


def verify_evidence(match: RequirementMatch, jd_text: str, candidate_text: str) -> None:
    """核对引用是否为对应资料中的非空连续原文；不通过则抛出 ValueError。"""
    # TODO：检查 JD 引文非空且存在于 jd_text；逐条检查候选人证据在 candidate_text 中。
    # raise NotImplementedError("任务 06.2b：请实现 verify_evidence")
    if match.jd_quote.strip() == "" or match.jd_quote not in jd_text:
        raise ValueError("JD 引文为空或不存在于 jd_text")
    for quote in match.candidate_quotes:
        if quote.strip() == "" or quote not in candidate_text:
            raise ValueError("候选人证据为空或不存在")


class MatchReport(BaseModel):
    """由多条岗位要求匹配结果组成的报告。"""

    model_config = ConfigDict(extra="forbid")
    matches: list[RequirementMatch] = Field(min_length=1)
