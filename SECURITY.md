# Security

Report a vulnerability in private. Use GitHub's "Report a vulnerability" in the Security tab. Do not open a public issue.

SkinnyRAG reads API keys only from environment variables. It never writes them to logs. By default, the Decider server listens on 127.0.0.1 only and asks for no key. Before you share it, set `SKINNYRAG_DECIDER_API_KEY`, so it answers only requests that carry this key, and put it behind HTTPS. Do not expose it directly on a public network interface.
