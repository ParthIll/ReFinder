# 0002. One search box with lenses

- Date: Dec 19, 2026
- Decided by: Andrew
- Status: accepted

## Context
- Adding images and recordings could split the app into separate modes or screens.
- The app today has one search box with filters (type, dates, size, folder) and a keyword mode.
- Users do not always know whether what they remember was in a document, a screenshot or a lecture.

## Decision
One search box. A lens row (All, Documents, Images, Recordings) changes how results look and which types are
shown first. Lenses are not separate apps or indexes.

## Alternatives considered
- Separate modes per media type: the user must guess where the thing is; each mode drifts into its own product.
- Only a type filter: works, but cannot show media-specific cards (thumbnail, timestamp, player).

## Consequences
- One ranking fuses every source (text, text read from images, transcripts, picture vectors). Lenses filter and
  restyle it.
- Result rows gain a thumbnail and a timestamp (MM-16); new result fields are added without changing old ones.
- Query words such as "photo", "screenshot", "video", "recording" become type hints in `evaluation/query_meta.py`.
