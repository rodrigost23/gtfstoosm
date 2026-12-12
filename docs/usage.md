# GTFS to OSM Converter Usage Guide

This guide explains how to use the GTFS to OSM converter to transform public transit data from the General Transit Feed Specification (GTFS) format into OpenStreetMap (OSM) relations.

## Basic Usage

The converter can be used as a Python library.

### Command-Line Interface

The basic syntax for the command-line interface is:

```bash
python -m gtfstoosm.cli --input /path/to/gtfs.zip --output output.osc
```

### Required Arguments

- `--input`, `-i`: Path to the input GTFS feed zip file
- `--output`, `-o`: Path where the output OSM XML file will be written

### Optional Arguments

#### Output Control

- `--exclude-stops`: Exclude stops from the output (default: False)
- `--exclude-routes`: Exclude routes from the output (default: False)
- `--add-missing-stops`: Add stops that are missing from the OSM database to the output (default: False)
  - Note: Cannot be used with `--exclude-stops`
- `--way-matcher {graph,valhalla}`: How the ways of each route are found (default: `graph`)
  - `graph` downloads the current roads from Overpass and searches the cheapest legal path from stop to stop. The GTFS shape only prices the roads (the closer, the cheaper; roads made for buses are cheaper still). The ways come out connected and follow one-way streets. A way used only in part is kept whole and logged, since splitting ways is not done. If Overpass cannot be reached, the route gets no ways
  - `valhalla` map-matches the GTFS shape on the public Valhalla server's road network. Its map can be older than OSM, so ways split or added recently can be skipped, and the result is not checked for gaps
- `--html-report`: Also write an interactive HTML report next to the output file, with the same base name (`out.osc` → `out.html`) (default: False)
  - One page for all the route variants of the run, chosen from a drop-down: the existing OSM relation's ways against the generated ones, with the GTFS shape and the stops
  - Zoom, pan, layer toggles and a popup with the way ID and name on click. The base map is Colorful (VersaTiles), so it needs an internet connection
  - Geometry comes from the OSM API's JSON endpoints. If the report fails, the `.osc` is still written and a warning is logged
- `--overwrite`: Replace every tag the feed gives on existing relations and platforms, names included (`name`, `from`, `to`, `opening_hours`, `interval`...). Tags the feed does not give are kept, and nothing is deleted. Without it, names and `from`/`to` are never changed. Works in a normal run, unlike `--tags-only`
- `--force-conflict`: Write existing relations with the version before the current one (never below 1), so JOSM shows a conflict to resolve instead of applying them directly (default: False)
  - It only sets the `version` attribute of the output, it does not change any tag, and it is not the same as `--overwrite`
  - Without it, existing relations are written with the version they had when they were downloaded, so JOSM applies them directly
  - A relation at version 1 still applies without a conflict, and so does one that is not matched to an existing relation

#### Tags-only mode

- `--tags-only`: Only update the tags of relations that already exist in OSM (default: False)
  - Skips stops and ways entirely (no node query, no Valhalla map matching), so it is much faster
  - Existing relations keep their members as they are; relations not found in OSM are not created
  - Overwritten from GTFS: `from`, `to`, `colour`, `network`, `opening_hours`, `interval` and the `gtfs:*` link tags. Only the keys GTFS actually computed are replaced
  - Filled only when missing: `operator` (GTFS gives the agency, which is usually the network, not the company running the line), `duration`
  - Never touched: `name`, `description`
  - Feed name: when the relation keeps a `name` that differs from the one the feed gives (`<ref> <long name> (<description>)`), the feed's name is written as an XML comment (`<!-- GTFS name: ... -->`) before the element, not as a tag. It is not written when the names are the same, and it only appears in the output when the element has other changes. Existing platforms get the same: an existing stop name is kept, and the feed's `stop_name` goes in the comment when it differs. Older `gtfs:name` tags are left as they are
  - **No tag is ever deleted.** If GTFS does not compute an interval, a hand-mapped `interval` or `interval:conditional` stays as it is
  - `opening_hours` runs from the first departure to the last arrival of the variant, per group of days; for frequency-based trips it runs from the start to the end of the frequency windows. Sunday always carries `PH` (`Su,PH`, `Sa-Su,PH`)
  - `interval` is the dominant headway (the one that covers most service time), from `frequencies.txt` when the feed has it, otherwise from the gaps between departures at the first stop. `interval:conditional` is never generated, and an existing one is left untouched
  - Variants are matched to existing relations by `gtfs:shape_id`, then by shared stops and direction, `from`/`to`, and finally `gtfs:route_id` or name. Two directions of a line are never paired
  - In the normal mode (without `--tags-only`) an existing relation keeps its `opening_hours`, `interval` and `interval:conditional` untouched, but gets the GTFS ones when it has none
  - Cannot be combined with `--add-missing-stops`, `--exclude-stops` or `--exclude-routes`
  - Combine with `--relation-tags` to set extra tags such as `network:wikidata`

#### Splitting the output

- `--split N`: Write at most `N` modified relations per file, as `output-001.osc`, `output-002.osc`, ... (`-o output.osc`)
  - Useful when many relations changed: JOSM downloads the current version of each one to build conflicts, so smaller files load much faster and make smaller changesets
  - A route_master and its variants (same `ref`) always stay in the same file, so a file can exceed `N` if one `ref` has more relations than that
  - New elements and modified nodes go in the first file
  - Without `--split`, a single file is written

#### Route Filtering

- `--route-ref-pattern`: Regex pattern to filter routes by their **ref**, i.e. the GTFS `route_short_name` (the number or code shown on the vehicle, and the `ref` tag in OSM)
  - Example: `"^11$"` - Only line 11 (not 110)
  - Example: `"^1[0-5]$"` - Lines 10 to 15
  - Example: `"^(10|20|30)$"` - Only lines 10, 20, or 30
- `--route-id-pattern`: Regex pattern to filter routes by their GTFS `route_id`. Many feeds use opaque ids (e.g. `20000111110` for line 11), so prefer `--route-ref-pattern` unless you need a specific id. This option was called `--route-ref-pattern` before; the name now refers to the ref
  - Example: `"^[0-9]+$"` - Only numeric route IDs
  - Example: `"^20000111110$"` - One exact route id
- Both can be used together: a route has to match both

#### Stop Matching

- `--stop-search-radius`: Radius in meters to search for existing OSM stops (default: 10.0)
  - Decrease for more precise matching in dense areas
  - Accepted up to 100 meters; a larger value is refused with an error (the Overpass box and the number of candidates grow too much)
  - An existing stop can be a node or a way (`highway=bus_stop` / `public_transport=platform`).
    For a way, the distance is measured to its line (to the nearest point of it, and `0` inside
    a closed way), not to its centre, so a stop at the end of a long platform or at the corner
    of a terminal still matches. A way matched this way is added to the route as a `way`
    member with `role=platform`, and gets the same GTFS tags as a node, except `highway`: a way
    gets no `highway` tag from the tool (`public_transport=platform` is enough; `highway=bus_stop`
    is for nodes). An existing `highway` tag is never rewritten. Ways tagged only
    `highway=platform` + `bus=yes` are found too
  - Order of matching: an existing `gtfs:stop_id`, then an existing `ref` equal to the stop's
    `platform_code` or `stop_code` (ignoring case and spaces), then a platform with a very similar
    `name`, then the nearest platform. A `ref` match wins over a nearer node or way, but must be
    within twice the search radius, since refs such as `A9` repeat across terminals. These GTFS
    codes are only used to match: they are never written to the OSM elements
  - Matching by name is for stops with no id and no ref in OSM, and uses the same wider area as
    `ref` (twice the search radius). Names are compared without case, accents, punctuation or
    stopwords (`de`, `da`...), with abbreviations expanded (`R.` is `Rua`, `Av.` is `Avenida`),
    and need at least 85 % similarity. Short words and numbers must be identical, so
    `Plataforma C9` never matches `Plataforma C4`. `Terminal X :: Plataforma C9` is also tried as
    `Plataforma C9`. If two platforms are about equally similar the name is not used, and the
    nearest platform within the search radius decides
  - Stations (`public_transport=station`, `amenity=bus_station`) are terminal buildings and
    are never matched
  - Overpass mirrors are tried in order; when the last one fails the list starts again from the
    first, two passes in all (`ROUNDS` in `overpass.py`). If every attempt fails, the run stops
    with an error instead of treating it as "no stops found". Each attempt can take up to 60 s,
    so a run against a fully down service can take several minutes before it stops. The same goes for looking up the relations that already
    exist in OSM: a failed lookup aborts, it never turns the route into a new relation

#### Route Options

- `--add-route-direction`: Add route direction information to the output (default: False)
  - Adds directional tags to help distinguish route variants

#### Logging

- `--verbose`, `-v`: Enable verbose (DEBUG level) logging for troubleshooting

## Examples

### Basic Conversion

Convert an entire GTFS feed to OSM:

```bash
python -m gtfstoosm.cli -i transit_agency.zip -o transit_routes.osc
```

### Converting Only Routes for a Specific Agency

If your GTFS feed contains data from multiple agencies:

```bash
python -m gtfstoosm.cli -i regional_transit.zip -o city_bus.osm --agency CITYBUS
```

## Python API Usage

You can also use the converter as a Python library in your own code:

```python
from gtfstoosm.convert import convert_gtfs_to_osm

# Basic conversion
convert_gtfs_to_osm('path/to/gtfs.zip', 'output.osc')

# Conversion with options
convert_gtfs_to_osm(
    input_feed='path/to/gtfs.zip',
    output_file='output.osc',
    exclude_stops=False,
    exclude_routes=False,
    add_missing_stops=True,
    stop_search_radius=5.0,
    add_route_direction=True,
    route_ref_pattern='^[0-9]+$'  # by route_short_name; route_id_pattern filters by route_id
)
```

## Output Format

The converter generates standard OSM XML files containing:

1. Nodes for transit stops with appropriate tags (new stops only with `--add-missing-stops`;
   existing platforms mapped as nodes or ways are tagged in a `<modify>` block):
   - `public_transport=platform`
   - `highway=bus_stop`
   - `name=*` (from GTFS stop_name)

2. Relations for routes with tags:
   - `type=route`
   - `route=*` (bus, tram, train, etc. based on GTFS route_type)
   - `name=*`: `<route_short_name> <route_long_name> (<route_desc>)`, with the feed's own text and no fixed prefix, e.g. `11 Santa Cruz - Terminal Alvorada (Parador)`. The parentheses are left out when the route has no description. Only used for new relations; an existing relation keeps its name
   - `ref=*` (from GTFS route_short_name)
   - `gtfs:route_id=*` and `gtfs:shape_id=*`
   - `public_transport:version=2`

3. Route master relations for grouping variants of the same route (same `ref`), named like the variants. A line often has several variants per direction (e.g. a night service that skips stops); each one is a relation of its own. They are listed in the master with the fullest variant first and outbound (`direction_id` 0) before inbound, so the directions alternate

## Importing to OSM

The generated OSM files are not meant to be uploaded directly to OpenStreetMap. Note that this application does not check for existing relations. Instead:

1. Use the JOSM editor to open the generated OSM file
2. Review and adjust the data as needed
3. Upload using proper changeset tags and comments

Always follow the [OSM Import Guidelines](https://wiki.openstreetmap.org/wiki/Import/Guidelines) when importing any data to OpenStreetMap.

## Troubleshooting

### Common Issues

1. **Invalid GTFS feed**: Ensure your GTFS feed is valid by checking it with a GTFS validator
2. **Missing required files**: The GTFS feed must contain at least the required files (stops.txt, routes.txt, trips.txt, stop_times.txt)
3. **Memory issues with large feeds**: For very large GTFS feeds, try filtering by agency or route type

### Logging

Use the `--verbose` flag to enable detailed logging for troubleshooting:

```bash
python -m gtfstoosm.cli -i feed.zip -o output.osm --verbose
```
