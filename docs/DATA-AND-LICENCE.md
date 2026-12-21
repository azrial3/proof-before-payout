# Data and licence notes

## Where the numbers come from

The urgency model was trained by us on the official PetFinder.my AI Fur
Good starter dataset, downloaded from the competition data page. The
notebook in `notebooks/` shows the full analysis and reproduces the
headline numbers: grouped validation by rescuer, AUC 0.7583, top risk
decile 65.58% truly long-stay.

## What is deliberately not in this repository

Competition data is for competition, non-commercial use, and must not
be redistributed to non-participants. So this repository contains:

- no raw competition data,
- no dataset photos,
- no listing descriptions or other listing text,
- no rescuer identities.

The demo pets are sample profiles. Names and stories are invented,
and shelter names are Shelter A, Shelter B, and so on. The photos are
real animal photos from Wikimedia Commons under CC0/CC BY licences,
verified per file and credited in `../app/PHOTO-CREDITS.md`. The
animals pictured are not the named shelter pets. The waiting-risk scores and
colour features are outputs of our own model work. In a live version,
shelters would publish their own pets, photos, and words with consent.

## Licences

- Code: MIT, see `../LICENSE`.
- Documentation: CC BY 4.0.
- Photos in `app/photos/`: each under its own CC0/CC BY licence as
  listed in `../app/PHOTO-CREDITS.md`, not covered by the MIT licence.
- The starter dataset itself remains under the competition rules and
  is not included or relicensed here.

## Payments and records in the demo

Checkout is a sandbox simulation, labelled on screen. No real money
moves and no card details are asked for. Demo events are stored only in
the visitor browser with localStorage; production would use a shared
append-only ledger backend. Record seals are SHA-256
hashes computed in the browser. The hash chain makes quiet edits visible;
it does not prove a photo or receipt is genuine. In production, money would stay in
ringgit in a verified holding account, released to the shelter or its
partner clinic only against recorded proof, with seals anchored
outside our own database, testnet first. No donor personal data is
published, and none goes into the record seals.
