# Security Policy

## Reporting a vulnerability

Please do not open a public issue for a suspected vulnerability. Use GitHub's private vulnerability reporting for this repository. Include reproduction steps, affected components, impact, and any suggested mitigation.

## Project status

This project is pre-release and is not yet approved for sensitive or regulated data. Model outputs, retrieved content, and tool calls must be treated as untrusted.

## Security boundaries

- The model server must not be exposed directly to the public internet.
- Tools require explicit schemas, allowlists, timeouts, and least-privilege credentials.
- User documents and conversation data require server-side authorization checks.
- Secrets belong in environment or secret-management systems, never in source control.
