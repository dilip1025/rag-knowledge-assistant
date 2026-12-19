# API and Integrations

## API keys
API keys are created under Settings > Developer. Each key is shown only once at creation time, so store it in a secrets manager. Keys can be scoped to read-only or read-write access. To rotate a key, create a new key, deploy it, and then revoke the old one; revoked keys stop working immediately.

## Rate limits
The REST API allows 600 requests per minute per workspace on paid plans and 60 requests per minute on the Free plan. When the limit is exceeded the API returns HTTP 429 with a Retry-After header. Clients should back off exponentially.

## Webhooks
Webhooks deliver events such as file.created and member.removed to your HTTPS endpoint. Every delivery is signed with an HMAC-SHA256 signature in the X-Nimbus-Signature header. Failed deliveries are retried with exponential backoff for up to 24 hours.

## Native integrations
Nimbus integrates with Slack, Microsoft Teams, Jira and GitHub. The Slack integration posts notifications to a channel and lets users search Nimbus files with the /nimbus command.
