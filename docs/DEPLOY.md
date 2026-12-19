# Deploying the demo

The demo is static and lives at the repository root, so GitHub Pages
serves it directly from the main branch. There is no build step, no
server, no API key, and no environment variable. Matching and record
checking run in the visitor's browser. The uploaded pet photo never
leaves the visitor's device.

Sample pet photos are embedded in `photos.js` as data URIs, credited
per photo in `PHOTO-CREDITS.md`, so the whole demo is a handful of
static files with no photo hosting to keep alive.

Before going live, check:

1. `index.html`, `data.json`, and `photos.js` are all served.
2. The `?test=1` self test ends with E2E PASS.
3. The sandbox label is visible on the sponsor screen.
4. The demo stays online through judging, at least until winners are
   announced.
