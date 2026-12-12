"""LangChain @tool wrappers backed by a replaceable JobsProvider."""

from __future__ import annotations

import json
from typing import Optional

from langchain_core.tools import BaseTool, tool

from app.services.jobs_provider import JobSearchQuery, JobsProvider, JobsProviderError


def create_search_jobs_tool(provider: JobsProvider) -> BaseTool:
    """Create a LangChain @tool bound to the given JobsProvider instance."""

    @tool
    def search_jobs(
        role: str,
        location: str,
        seniority: Optional[str] = None,
        work_mode: Optional[str] = None,
        limit: int = 20,
    ) -> str:
        """Search for matching job postings for a clarified role and location."""
        query = JobSearchQuery(
            role=role,
            location=location,
            seniority=seniority,
            work_mode=work_mode,
            limit=limit,
        )
        try:
            postings = provider.search_jobs(query)
        except JobsProviderError as exc:
            return json.dumps({"error": str(exc), "results": []})
        return json.dumps([posting.model_dump() for posting in postings])

    return search_jobs
