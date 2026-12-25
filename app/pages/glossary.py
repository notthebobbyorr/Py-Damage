from __future__ import annotations

import re

import streamlit as st

from app.stat_names import stat_label


def _glossary(text):
    st.markdown(re.sub(r"^\*\*(.+?)\*\*:", lambda m: f"**{stat_label(m[1])}**:",
                       text, flags=re.MULTILINE))


def glossary_hitting():
    """Glossary - Hitting page"""
    st.title("Glossary - Hitting")

    _glossary("""
### Hitting Metrics Glossary

**Damage/BBE (%)**: Percentage of batted ball events that result in "damage" (extra-base hits or hard-hit balls likely to result in positive outcomes).

**90th Pctile EV**: The 90th percentile exit velocity for a player's batted balls.

**Pulled FB (%)**: Percentage of all batted ball events (BBE) hit at a launch angle of at least 20° with a handedness-adjusted spray angle below −15°. For example, 12 pulled fly balls in 100 BBE yield a rate of 12%.

**LA>=20 (%)**: Percentage of batted balls with launch angle of 20 degrees or higher (fly balls).

**0<LA<20 (%)**: Percentage of all BBE with a launch angle strictly above 0° and below 20°. A ball at exactly 0° counts toward LA<=0 (%), and one at exactly 20° counts toward LA>=20 (%).

**LA<=0 (%)**: Percentage of batted balls with launch angle of 0 degrees or lower (ground balls).

**SEAGER**: A composite metric measuring overall hitting quality and approach.

**Selectivity (%)**: Measure of a hitter's ability to swing at strikes and take balls.

**Hittable Pitches Taken (%)**: Of all pitches the hitter took, the percentage the model classified as hittable. For example, if 8 of 40 takes were hittable, the rate is 20%.

**Chase (%)**: Percentage of pitches outside the zone that the batter swings at.

**Z-Contact (%)**: Contact rate on pitches in the strike zone.

**Whiff Vs. Secondaries (%)**: Whiff rate against secondary pitches (breaking balls, offspeed).

**Whiff Vs. 95+ (%)**: Percentage of swings that missed on pitches of any type thrown at 95 mph or higher.

**Contact Over Expected (%)**: Contact rate compared to expected contact rate based on pitch characteristics. Only applied to hitter swings.
                
**pSwing (%)**: Percentage of pitches the hitter would be expected to swing at based on count, pitch location, and pitch traits.
                
**SBO**: Stolen Base Opportunities. Number of times a player was on base with the base ahead of him unoccupied.
                
**SB**: Stolen Bases.

**Swing Path Tilt (°)**: The tilt of the bat’s swing path, measured in degrees.

**Intercept X**: Horizontal inches away from the hitter's center of mass at which he makes contact or comes closest to the ball while swinging.

**Intercept Y**: Inches towards the pitcher, away from the hitter's center of mass at which he makes contact or comes closest to the ball while swinging.

**Takeoff (%)**: Percentage of SBO where the player attempted to steal the next base.                                
""")


def glossary_pitching():
    """Glossary - Pitching page"""
    st.title("Glossary - Pitching")

    _glossary("""
### Pitching Metrics Glossary

**Pitch Grade**: Overall pitch quality metric. Higher is better. Max is 80, min is 20. League median is typically within a few points of 50. Applied within pitch types.

**Execution Grade**: Pitch execution metric. Factors in location and tunneling with the rest of the pitcher's arsenal. Higher is better. Max is 80, min is 20. League median is typically within a few points of 50.

**FA mph**: Average fastball velocity.

**Max Velo (mph)**: Highest recorded pitch velocity in the selected sample. A pitch-type split includes only that type.

**FA VAA**: Vertical approach angle of that pitcher's most-used fastball. Lower values indicate a flatter fastball. A good rule of thumb is that a 4 or lower is an elite "rising" fastball. League average is typically around 5.

**FA Usage (%)**: Percentage of pitches that are fastballs (4-seam fastballs, sinkers, or hard cutters).

**BR Spin**: Avg spin rate (RPM) of a pitcher's breaking balls.

**SwStr (%)**: Swinging strike percentage.
                
**pSwStr (%)**: Expected swinging strike percentage based on pitch characteristics.

**pSwing (%)**: Percentage of pitches the pitcher would be expected to force a swing on based on count, pitch location, and pitch traits.
                
**Damage/BBE (%)**: Percentage of batted ball events that result in "damage" (likely extra-base hits or hard-hit balls) against that pitcher.
                
**pDamage/BBE (%)**: Expected percentage of batted ball events that would result in "damage" based on pitch characteristics.
                
**Ball (%)**: Percentage of pitches resulting in balls.

**Z-Contact (%)**: Contact rate on pitches in the strike zone.

**Chase (%)**: Percentage of pitches outside the zone that induce swings.

**CSW (%)**: Called strikes plus whiffs percentage.

**LA>=20 (%)**: Percentage of batted balls allowed with a launch angle of at least 20 degrees. Lower rates earn higher pitching percentiles.

**0<LA<20 (%)**: Percentage of all batted balls allowed with a launch angle strictly above 0° and below 20°. Exactly 0° counts toward LA<=0 (%) and exactly 20° counts toward LA>=20 (%).

**LA<=0 (%)**: Percentage of batted balls with launch angle of 0 degrees or lower (ground balls).

**Vertical Release (ft.)**: Vertical release point in feet.

**Horizontal Release (ft.)**: Horizontal release point in feet.

**Extension (ft.)**: Release point extension toward home plate in feet.

**VAA**: Vertical approach angle (for individual pitches). The vertical angle the ball enters the strike zone.

**HAA**: Horizontal approach angle (for individual pitches). The horizontal angle the ball enters the strike zone.

**VRA**: Vertical release angle (for individual pitches). The vertical angle the ball comes out of the pitcher's hand.

**HRA**: Horizontal release angle (for individual pitches). The horizontal angle the ball comes out of the pitcher's hand.

**IVB (in.)**: Induced vertical break in inches.

**HB (in.)**: Horizontal break in inches.

**Zone (%)**: Percentage of pitches thrown in the strike zone.
                
**SBO**: Stolen Base Opportunities. Number of times a player was on base with the base ahead of him unoccupied.

**Inferred Arm Angle**: an approximation of the pitcher's arm angle based on release traits and the pitcher's height.
                
**SB**: Stolen Bases.

**Takeoff Against (%)**: Percentage of SBO where a player attempted to steal the next base against the pitcher.        
""")
