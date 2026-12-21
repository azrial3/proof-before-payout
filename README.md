# Proof Before Payout

Sponsor a shelter pet in Malaysia. Your money waits in parts, and each
part is released only after the shelter shows a photo or a receipt.
Proof first, then the money moves.

Most people who give to a shelter worry about one thing: did my money
really reach the animal? This little system is built around that worry.

## How it works

1. **Find a pet who feels like family.** Upload a photo of your own pet.
   The demo finds a shelter pet who looks a bit like yours and has been
   waiting a long time. The photo never leaves your device.
2. **Money waits in parts.** A monthly sponsorship is held, not handed
   over. Stage 1 also requires light initial proof before any money moves: a dated pet photo with the sponsorship code, shelter confirmation, and a receipt. Vaccination money waits for the clinic receipt.
   Vet care waits for a photo update. No proof, no payout.
3. **Check it yourself.** Every movement is written into one public
   record, sealed with a SHA-256 proof hash. The demo has a screen where
   you redo the maths on a record: it matches. Add one ringgit: it
   fails, loudly. Nobody can quietly rewrite history after your money
   moves.
4. **Shelters earn trust.** Shelters who keep showing proof climb from
   New to Proven to Trusted, and their checks get faster. Showing proof
   stops being paperwork and becomes how a small shelter builds a name
   sponsors can check before giving.

## The model, in plain words

A model we trained ourselves estimates which pets are most likely to
wait a long time, so help goes there first. We checked it honestly:
5-fold GroupKFold by rescuer, because in real use the model meets
rescuers it has never seen. Grouped AUC 0.7583, and the top tenth of
pets by waiting risk are 65.58% truly long-stay. The full analysis,
including where the model gets it wrong, is in
`notebooks/proof-before-payout-notebook.ipynb`.

## Run the demo

```bash
python3 -m http.server 8791
# open http://127.0.0.1:8791/index.html
```

Add `?test=1` for the built-in end-to-end self test, `?matchdemo=1` for
a sample match, `?demo=1` for a seeded sandbox sponsorship. Open
`#verify` for the check-a-record screen.

## What is real, and what is not yet

Real today: the working demo, the model, the hold and release steps,
the public record, and the check-it-yourself screen. Not yet real:
checkout is a sandbox simulation and says so on screen, demo events are stored only in the judge browser with localStorage, record seals
are computed in the browser until outside anchoring is wired, and photo
matching compares colours rather than understanding the animal. A live
version would use a licensed Malaysian payment gateway with the same
hold, prove, and check steps.

The pets in the demo are sample profiles with invented names and
stories. Their photos are real animal photos under CC0/CC BY licences,
credited in `PHOTO-CREDITS.md`; the animals pictured are not the
named shelter pets. No competition photos, listing text, or raw data
are included in this repository. See `docs/DATA-AND-LICENCE.md`.

## Cost

The whole demo is static files, 3.81 MB, mostly photos. Matching and record
checking run on the visitor's own device, so there is no server
inference to pay for. Estimated running cost is below US$1 a month per
1,000 active users on free or near-free hosting, payment gateway fees
excluded and shown to sponsors openly. One RM30 monthly sponsor covers
that many times over.

## Repository layout

- `index.html`, `data.json`, `photos.js` the demo at the repository root,
  plain HTML, CSS, and JavaScript, no build step, served by GitHub Pages
- `notebooks/` the reproducible model notebook
- `src/` the model training script behind the notebook numbers
- `docs/` data and licence notes, deployment notes

## Licence

Code is MIT licensed, see `LICENSE`. Documentation is offered under
CC BY 4.0. Built for the PetFinder.my AI Fur Good hackathon, from
scratch, on the official starter dataset. The live PetFinder.my site
was not scraped, and no other participant's code, data, or findings
were used.


## Failure rules and operating cost

Each stage has a proof deadline. Exact duplicate photo or receipt hashes are
rejected, payout bank details must match the verified shelter or partner
clinic, and locked money after adoption, shelter closure, or missed proof
follows the sponsor choice recorded at checkout: next urgent pet, another
shelter, or refund where the gateway allows it. The hash chain makes quiet
edits visible; it does not prove a photo or receipt is genuine.

The demo trust thresholds are illustrative at small scale. Production promotion
would require more verified releases, on-time proof, cumulative value, and no
unresolved disputes. Human proof review is the main operating cost. Under an
explicit planning assumption of three reviews per sponsorship and RM20 per
reviewer hour, review cost for 10, 100, and 1,000 sponsors is RM50, RM500,
and RM5,000 per month at 5 minutes per review. A pilot must measure actual
review minutes before scaling.
