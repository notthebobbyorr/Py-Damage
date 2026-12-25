PERIODS = ("1st 4 months", "Last 2 months")
PERIOD_LABEL = "1st 4 / Last 2 months"
PERIOD_MONTH = 8
TIME_DIMENSIONS = {"split_half", "split_month", "split_period"}
DIMENSIONS = {"Opponent Hand": "split_hand", "Home / Away": "split_location",
              "Half": "split_half", "Month": "split_month", PERIOD_LABEL: "split_period",
              "Pitch Group": "split_pitch_group"}
PITCH_COLUMNS = {
    "pitches": "#", "bbe": "BBE", "pct": "Usage (%)", "TBF": "TBF", "GS": "GS", "IP": "IP",
    "stuff": "Pitch Grade", "grade_v13": "Execution Grade", "velo": "Velo", "max_velo": "Max Velo", "vaa": "VAA", "haa": "HAA",
    "vbreak": "IVB (in.)", "hbreak": "HB (in.)", "rpm": "RPM", "spin_efficiency": "Inferred Spin Efficiency (%)",
    "whiff_pct": "Whiff (%)", "SwStr": "SwStr (%)", "p_SwStr_pct": "pSwStr (%)", "Swing_pct": "Swing (%)", "Ball_pct": "Ball (%)", "Zone": "Zone (%)",
    "Z_Contact": "Z-Contact (%)", "Chase": "Chase (%)", "CSW": "CSW (%)", "Damage_pct": "Damage/BBE (%)",
    "p_Damage_pct": "pDamage/BBE (%)", "LA_gte_20": "LA>=20%", "LA_lte_0": "LA<=0%", "HR": "HR", "rel_z": "Vertical Release (ft.)", "rel_x": "Horizontal Release (ft.)",
    "ext": "Extension (ft.)", "BB_rpm": "BR spin", "FA_pct": "FA Usage (%)", "fastball_velo": "FA mph", "fastball_vaa": "FA VAA",
    "miss_distance": "Avg Miss Distance (in.)",
}
