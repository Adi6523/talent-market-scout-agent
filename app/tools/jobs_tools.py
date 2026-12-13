"""LangChain @tool wrappers backed by a replaceable JobsProvider or provider registry."""

from __future__ import annotations

import json
from typing import Optional, Union

from langchain_core.tools import BaseTool, tool

from app.services.jobs_provider import JobSearchQuery, JobsProvider, JobsProviderError


def create_search_jobs_tool(
    provider: Union[JobsProvider, dict[str, JobsProvider]],
) -> BaseTool:
    """Create a LangChain @tool bound to a JobsProvider or a named provider registry."""
    if isinstance(provider, dict):
        providers_map = dict(provider)

        @tool
        def search_jobs(
            role: str,
            location: str,
            provider_name: Optional[str] = None,
            seniority: Optional[str] = None,
            work_mode: Optional[str] = None,
            limit: int = 20,
        ) -> str:
            """Search for matching job postings for a clarified role, location, and optional provider."""
            query = JobSearchQuery(
                role=role,
                location=location,
                seniority=seniority,
                work_mode=work_mode,
                limit=limit,
            )
            if provider_name:
                target = providers_map.get(provider_name)
                if target is None:
                    return json.dumps(
                        {
                            "provider": provider_name,
                            "role": role,
                            "location": location,
                            "work_mode": work_mode,
                            "results": [],
                            "error": f"Provider '{provider_name}' is not configured.",
                        }
                    )
                try:
                    postings = target.search_jobs(query)
                    return json.dumps(
                        {
                            "provider": provider_name,
                            "role": role,
                            "location": location,
                            "work_mode": work_mode,
                            "results": [posting.model_dump() for posting in postings],
                            "error": None,
                        }
                    )
                except JobsProviderError as exc:
                    return json.dumps(
                        {
                            "provider": provider_name,
                            "role": role,
                            "location": location,
                            "work_mode": work_mode,
                            "results": [],
                            "error": str(exc),
                        }
                    )

            batches = []
            for p_name, target in providers_map.items():
                try:
                    postings = target.search_jobs(query)
                    batches.append(
                        {
                            "provider": p_name,
                            "role": role,
                            "location": location,
                            "work_mode": work_mode,
                            "results": [posting.model_dump() for posting in postings],
                            "error": None,
                        }
                    )
                except JobsProviderError as exc:
                    batches.append(
                        {
                            "provider": p_name,
                            "role": role,
                            "location": location,
                            "work_mode": work_mode,
                            "results": [],
                            "error": str(exc),
                        }
                    )
            return json.dumps({"batches": batches})

        return search_jobs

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
