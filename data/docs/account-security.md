# Account Security

## Resetting your password
To reset a forgotten password, click "Forgot password" on the sign-in page and enter your work email. A reset link is emailed within two minutes and expires after 30 minutes. If the link has expired, request a new one; older links stop working as soon as a new link is issued.

## Two-factor authentication
Workspace owners can require two-factor authentication (2FA) for every member under Settings > Security. Nimbus supports authenticator apps (TOTP) and hardware security keys (WebAuthn). SMS codes are not supported because of SIM-swap risk. Each user receives ten single-use recovery codes when they enable 2FA.

## Locked accounts
After five failed sign-in attempts in fifteen minutes, an account is locked for 30 minutes. Workspace owners can unlock a member early from the Members page. Support cannot bypass a lock for security reasons.

## Single sign-on
SAML single sign-on is available on the Business and Enterprise plans. Supported identity providers include Okta, Microsoft Entra ID and Google Workspace. When SSO is enforced, password sign-in is disabled for all members except workspace owners, who keep a break-glass password.
