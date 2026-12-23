# Security

Report a problem privately: on GitHub, open the **Security** tab and choose
**Report a vulnerability**. If that button is missing, open an issue saying only
that you found a problem, without the details.

- No passwords or API keys belong in this repository, in `web/config.js` or in
  an issue. The API stores only SHA-256 hashes of its keys, in the host's
  settings. The Groq key, if used, lives only in Vercel's settings.
- The public page sends nothing anywhere: every sum runs in the visitor's
  browser. Its security policy blocks connections to any other address, except
  the AI note writer if you switch that on.
- The API refuses to start without a key, limits each key to 60 requests a
  minute, refuses bodies over 10 KB and never logs a key. Its audit log does
  hold deal terms, so treat that log as confidential.
