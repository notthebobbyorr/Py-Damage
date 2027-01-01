from __future__ import annotations

import pandas as pd
import streamlit as st


FEATURE_TIMELINE: list[dict[str, str]] = [
    {
        "date": "2027-01-01",
        "title": "Pitch Grade scales",
        "description": (
            "Fixed a bug that allowed position player pitching to affect Pitch Grade scales. "
            "These were inflating the fastball grades of legitimate pitchers."
        ),
    },
    {
        "date": "2026-12-28",
        "title": "Rolling Plots",
        "description": (
            "Added pitcher handedness splits to player cards. You can now isolate a hitter’s performance "
            "against LHP or RHP, or compare both on the same rolling plot."
        ),
    },
    {
        "date": "2026-12-25",
        "title": "Player cards, season splits, radar charts and Savant bat tracking",
        "page": "Sidebar → Player search · Compare · Percentiles",
        "description": (
            "Search for a hitter or pitcher in the sidebar to open their **player card**.\n\n"
            "- **Compare seasons.** Switch between **Skills**, **MLB official**, **Savant** and "
            "**Pitch Type Splits**. Include available MiLB seasons, review MLB career totals and "
            "season averages, or compare percentile ranks across up to four seasons in **Season grid**. "
            "**Paired dots** compares the selected year with the previous year.\n\n"
            "- **Radar chart percentiles.** Raw radar comparisons now use the same qualifying group "
            "as **Constant** percentiles. Hitters need at least 150 PA and pitchers need at least "
            "150 TBF in the same season and at the same level.\n\n"
            "- **Compare parts of a season.** You can now select **1st 4 months** and **Last 2 months** "
            "wherever the app offers splits, including the **Period** menu in each player card plot. "
            "The first period covers games through July 31, including March games. The second starts "
            "August 1 and includes October games. Use **Changes** to compare the two periods.\n\n"
            "- **Explore two plots side by side.** Choose **Zone**, **Batted balls** or **Rolling** "
            "independently in each panel. Combine seasons, counts, pitch types and event filters.\n\n"
            "- **Read the maps.** Select **Barrels** and filter to **All BBE**. Suppose a hitter had "
            "60 barrels. In one area of the strike zone, "
            "he barreled 6 of 20 batted balls. **(%) of All Events** tells you what share of his barrels "
            "came from that area (6 of 60, or **10%**). **(%) of Nearby Plays** tells you how often he "
            "barreled the ball there (6 of 20, or **30%**). Both estimates use your filters. "
            "Color points by pitch type to see a breakdown in the table below.\n\n"
            "- **Track trends.** In Rolling, compare multiple stats, seasons or pitch types over a "
            "window of games or days. Choose **Usage (%)** to see how a pitch mix changes over time.\n\n"
            "**Bat tracking now follows Baseball Savant’s competitive swing criteria** across cards, "
            "splits and leaderboards. Full MLB seasons use published Savant values where available. "
            "We identify competitive swings for each hitter, season and level before applying filters, "
            "so a split’s average swing speed can differ from the full-season figure."
        ),
    },
    {
        "date": "2026-11-09",
        "title": "Modeled Metrics in Pitching Splits",
        "page": "Pitchers / Individual Pitches → Splits",
        "description": (
            "Execution Grade, pSwStr (%), and pDamage/BBE (%) are now available in the standard "
            "and Combined Splits tabs. Execution Grade uses pitch types with at least five "
            "scored pitches in the selected split."
        ),
    },
    {
        "date": "2026-10-22",
        "title": "Pitch Type Splits, Bat Tracking, Combined Splits, Updated Filtering & Plots",
        "page": "Hitters / Pitchers / Individual Pitches / Team Hitting / Team Pitching / Leagues",
        "description": (
            "- Added **Pitch Type Splits** to Hitter popouts: hitter skill measures and bat-tracking stats (when available) against Fastballs, Sinkers, Breaking, and Offspeed groups.\n\n"
            "- A sortable, filterable **Pitch Type Splits leaderboard** is available as a tab on the Hitter Splits page.\n\n"
            "- Added **Pitch Type Splits** tabs to the Team Hitting and League Hitting pages.\n\n"
            "- Expanded available stats for Team and League Hitting to include **bat-tracking metrics** where available.\n\n"
            "- Created **Combined Splits** tabs in the Splits area for Hitters, Pitchers, and Individual Pitches, and on the Team Hitting and Team Pitching pages. These let you create new combinations of splits, such as pitch usage by month and batter handedness.\n\n"
            "- Added **upper limits** to the filter panel options. For example, limit tables to pitchers who made fewer than five starts to examine mostly relievers. Available filtering options are pitches, PA/TBF, IP, GS, and BBE.\n\n"
            "- Expanded the **plot feature** to include line plots and categorical (discrete/factor), continuous, and chronological data types. Also added customizable plot labels.\n\n"
            "- Added **Avg Miss Distance (in.)** and **Whiff (%)** (total whiffs divided by total swings) to all tables.\n\n"
            "- Added **bat-tracking percentiles** to the Hitter Percentiles page."
        ),
    },
    {
        "date": "2026-10-07",
        "title": "Expanded Comps: Minor League Searches, Pool Filters & Presets",
        "page": "Hitters / Pitchers / Individual Pitches → Comps",
        "description": (
            "- **Find minor league matches for MLB profiles**: Hitter, Pitcher, and Pitch Comps now let you search MLB, minor league, or combined result pools using an MLB or minor league target. Hitter and Pitcher Comps support MLB-equivalent translated profiles.\n\n"
            "- **Control the result pool**: Choose minor league levels, batter or pitcher handedness, and playing-time minimums or optional maximums. Comparisons use regular-season records, and results show each row's source level.\n\n"
            "- **Comparison presets**: Hitters offer **Overall, Over the plate, Batted Ball, and Bat Path**; Pitchers offer **Overall, Traits & Usage, and Outcomes**; Pitches offer **Shapes, Angles, and Outcomes**. Choose **Custom** to build your own comparison, or edit a preset's selected columns."
        ),
    },
    {
        "date": "2026-10-03",
        "title": "MLB official stats popouts",
        "page": "Hitters / Pitchers / Team Hitting / Team Pitching",
        "description": "Click/Select a row on the Hitter, Pitcher, Team Hitting, or Team Pitching stats pages to view their official season totals. Click again to collapse. Available on Stats, Percentiles, and Comps pages for Hitters and Pitchers.",
    },
    {
        "date": "2026-10-02",
        "title": "Stat Filters and Team Plot Labels",
        "page": "Hitters / Pitchers / Individual Pitches / Leagues / Teams",
        "description": (
            "- Added handedness filters to Hitter, Pitcher, and Pitches stat pages\n"
            "- Added level filters to league stat pages\n"
            "- Changed plot labels on Team stat pages"
        ),
    },
    {
        "date": "2026-09-07",
        "title": "Player Changes and Pitch Game Traits",
        "page": "Hitters / Pitchers: Changes; Teams: Team Hitting / Team Pitching > Changes; Individual Pitches: Gamelogs",
        "description": (
            " - **Player Changes**: Compare player metrics between seasons, months, or halves with sample thresholds for both periods. Choose **By Stat** for player rankings or **By Player** for a full available statistical profile with before, after, and delta values.\n\n"
            " - **Team Changes**: Team Hitting and Team Pitching now include Changes tabs with By Stat rankings and By Team before/after profiles.\n\n"
            " - **Pitch Traits**: Pitch game logs now include IVB, HB, and RPM alongside velocity, plus pitch-type filters in **By Date** and **By Player**. **Date Range** shows average velocity, IVB, HB, and RPM in both display modes."
        ),
    },
    {
        "date": "2026-06-14",
        "title": "Radar Comparisons, Custom Columns, Cross-Type Pitch Comps & Date-Range Gamelogs",
        "page": "Compare → Radar Comparisons / any stats table → Column filters / Individual Pitches → Pitch Level Comps / all Gamelogs pages → Date Range",
        "description": (
            " - **Radar Comparisons** (new **Compare** section): pick up to 4 player-seasons and overlay them on a spider plot. Choose Hitter or Pitcher, Raw or Auto-Regressed values, and a template (e.g. Over the Plate, Batted Ball, Bat Path, Stuff/Traits, Overall). Each spoke is a league-wide percentile, and 'lower-is-better' stats are flipped so a bigger shape is always better. \n\n"
            " - **Custom Columns**: open the **Column filters** expander on any stats table to build your own column from existing ones — pick 2+ columns, choose an operator (+, −, ×, ÷), and name it (e.g. HR ÷ BBE → 'HR rate'). It sorts, filters, and downloads like any other column. Custom columns last for your session. \n\n"
            " - **Cross-Type Pitch Comps**: on Pitch Level Comps you can now turn off 'Filter within pitch group' to compare across pitch types — e.g. a lefty changeup vs. a righty sweeper — with an option to compare against all pitches or all non-fastballs. \n\n"
            " - **Date-Range Aggregates** on every Gamelogs page (Hitters, Pitchers, Individual Pitches, Team Hitting, Team Pitching): a new **Date Range** tab lets you pick a start and end date and roll the games in that span into a single line — either raw counts or the rates as shown on the main stats pages — with the per-game rows listed beneath the total."
        ),
    },
    {
        "date": "2026-05-15",
        "title": "Percentile Modes — Customizable vs. Constant",
        "page": "Hitters / Pitchers / Individual Pitches → Percentiles",
        "description": (
            "Each percentile page now has a **Percentile Mode** toggle at the top of the filter panel. \n\n"
            "**Customizable** (default) keeps the existing behavior — percentiles recompute from the population after applying filters. \n\n "
            "**Constant** uses a fixed, stable percentile basis drawn from the Regular Season, 150+ PA for Hitters / 150+ TBF for Pitchers / 150+ pitches for Individual Pitches per season and level. "
            "Tip: Use Constant when viewing a single player across multiple years — otherwise the dynamic recompute would rank the player only against themselves and return 100th percentile in every category. "
        ),
    },
    {
        "date": "2026-05-12",
        "title": "Team Splits, New Stats, & Pitch-Level Comps",
        "page": "Teams → Splits / Hitters → Individual Stats / Individual Pitches → Shapes and Outcomes / Individual Pitches → Pitch Level Comps",
        "description": (
            " - Added team-level splits (vs. L/R, Home/Away, 1st/2nd Half, Monthly) on the Team Hitting and Team Pitching pages. \n\n"
          " - Added Swing Path Tilt (°), Bat Speed (mph), Swing Length (ft), Fast Swing (%), Intercept X (in.) and Intercept Y (in.) to the Hitter stats page.\n\n"
          " - Added Inferred Arm Angle to the Pitcher stats page. \n\n"
          " - Added Vertical and Horizontal Release Angles to the Individual Pitches shapes and outcomes page. \n\n"
          " - Added Pitch Level Comps for finding similar pitch-seasons by velo, shapes, release traits, or results. Every column from the Shapes and Outcomes page is available to form the comparison, and pitches are compared within broad pitch group buckets (fastballs to other fastballs, breaking balls to other breaking balls, etc.)."
        ),
    },
]


def home_page():
    """Welcome/Home page"""
    st.title("The App & New Features")

    st.markdown(
        """
Welcome! Here you will find metrics I've developed for isolating and analyzing
the core skills that define hitters & pitchers at a player and team level. I made frequent use of these statistics in my player analysis work at BaseballProspectus dot com
(https://www.baseballprospectus.com/author/ringtheodubel/) and for developing my fantasy strategies.

You may recognize some of these from my Shiny app (https://therealestmuto.shinyapps.io/Damage/) but these have been updated with data from 2015-2025 and are slightly more
accurate and interpretable from their prior versions. SEAGER has a higher average total while Damage is lower, while the pitch metrics have been
converted to an overall pitch grade using the 20-80 scale familiar to baseball fans and applied within pitch types.

Each page contains some new statistics to go along with those you may already be familiar with from the other app, and each page can be filtered by logical conditions in the column filters dropdown.

Each page also features the ability to create a 2D visualization of the data, and the tables have conditional formatting similar to
what you'll find on BaseballSavant, except in this case it's green=better and red=worse.

I hope you find everything useful!

-Robert Orr (https://twitter.com/NotTheBobbyOrr or https://bsky.app/profile/notthebobbyorr.bsky.social)
"""
    )

    st.markdown("---")
    st.subheader("The Pages")
    st.markdown(
        """
Navigate via the sidebar to explore the pages available:

The Auto Regressed (AR) pages contain the same information as the Individual Stats pages but have been
stabilized for smaller samples to make players comparable across different seasons and playing time.

The Comps pages allow you to see similar player-seasons based on the same stats you'll find on the Stats and AR pages. The criteria used to make the comparison is customizable via the Similarity Score Columns area, where each metric available in the dataset can be included or excluded from the similarity calculation. The Similarity Score is displayed as a percentile compared to all other player-seasons in the dataset.

The Splits pages contain breakdowns by platoon matchup (vL/vR), home/away, halves, months, and games through July vs. August onward.

There are glossaries containing explanations for each statistic you may not recognize.

Pitch level comps are in the works and will be added soon, and I hope to have my own skill projections up before the 2026 season begins!
"""
    )
    st.write(f"Last Update: {pd.Timestamp.today().date()}")


def home_timeline():
    """What's New — chronological log of feature/page additions."""
    st.title("What's New")
    st.caption(
        "A running log of new features, pages, and notable changes — newest first. "
        "Use this to catch up on anything that's been added since your last visit."
    )
    st.markdown("---")

    if not FEATURE_TIMELINE:
        st.info("No entries yet — check back soon.")
        return

    sorted_entries = sorted(
        FEATURE_TIMELINE, key=lambda e: e.get("date", ""), reverse=True
    )
    for entry in sorted_entries:
        date = entry.get("date", "")
        title = entry.get("title", "")
        page = entry.get("page", "")
        description = entry.get("description", "")
        try:
            date_dt = pd.to_datetime(date)
            date_label = f"{date_dt.strftime('%B')} {date_dt.day}, {date_dt.year}"
        except Exception:
            date_label = date or ""
        st.markdown(f"### {date_label} — {title}")
        if page:
            st.caption(f"📍 {page}")
        st.markdown(description)
        st.markdown("---")
