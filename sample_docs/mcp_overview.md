# Model Context Protocol Overview

The Model Context Protocol (MCP) is an open standard introduced by Anthropic
in November 2024. It defines a universal way for AI applications to connect to
external tools and data sources. Before MCP, every model-to-tool integration
required a bespoke adapter. MCP replaces those point-to-point integrations with
a single standardized protocol, often compared to how USB-C unified device
connectors.

An MCP server can expose three kinds of capability. Tools are actions the model
can invoke, similar to POST endpoints. Resources are read-only pieces of data
the host can load into context, similar to GET endpoints. Prompts are reusable
templates that standardize common interaction patterns.

MCP servers communicate with hosts over transports such as stdio, Server-Sent
Events, and Streamable HTTP. The stdio transport is the most common choice for
local desktop integrations.
