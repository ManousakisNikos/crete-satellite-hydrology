from bisect import bisect_left, bisect_right
from time import monotonic

import pandas as pd
import streamlit as st


def adjacent_date(days, current, direction):
    if direction < 0:
        index = bisect_left(days, current) - 1
    else:
        index = bisect_right(days, current)

    if 0 <= index < len(days):
        return days[index]

    return None


def pause_playback():
    st.session_state["timeline_playing"] = False


def start_playback():
    st.session_state["timeline_playing"] = True


def move_date(key, days, direction):
    pause_playback()

    target = adjacent_date(
        days,
        st.session_state[key],
        direction
    )

    if target is not None:
        st.session_state[key] = target


@st.fragment(run_every=1)
def playback_tick(key, days, deadline):
    if not st.session_state.get("timeline_playing", False):
        return

    if monotonic() < deadline:
        return

    target = adjacent_date(
        days,
        st.session_state[key],
        1
    )

    if target is None:
        pause_playback()
    else:
        st.session_state["timeline_pending"] = (key, target)

    st.rerun()


def show_timeline(
    master,
    selected_sensor,
    station_id,
    dataset_name
):
    first_date = master["date"].min()
    last_date = master["date"].max()

    calendar = pd.date_range(
        first_date,
        last_date,
        freq="D"
    ).date.tolist()

    filtered = master.copy()

    if selected_sensor != "All":
        filtered = filtered.loc[
            filtered["sensor"].eq(selected_sensor)
        ]

    st.markdown("### Acquisition timeline")

    c1, c2 = st.columns([3, 1])

    mode = c1.selectbox(
        "Timeline navigation",
        [
            "Calendar days",
            "Available acquisitions",
            "Selected station acquisitions"
        ],
        index=1
    )

    speed = c2.selectbox(
        "Playback interval",
        [2, 4, 8],
        index=1,
        format_func=lambda value: f"{value} seconds"
    )

    if mode == "Calendar days":
        navigation_dates = calendar

    elif mode == "Selected station acquisitions":
        navigation_dates = sorted(
            filtered.loc[
                filtered["station_id"].eq(station_id),
                "date"
            ].unique().tolist()
        )

    else:
        navigation_dates = sorted(
            filtered["date"].unique().tolist()
        )

    key = f"timeline_{dataset_name}"

    context = (
        dataset_name,
        selected_sensor,
        station_id,
        mode
    )

    if st.session_state.get("timeline_context") != context:
        pause_playback()
        st.session_state["timeline_context"] = context
        st.session_state.pop("timeline_pending", None)

    if (
        key not in st.session_state
        or st.session_state[key] not in calendar
    ):
        st.session_state[key] = first_date

    pending = st.session_state.pop(
        "timeline_pending",
        None
    )

    if pending is not None:
        pending_key, pending_date = pending

        if pending_key == key and pending_date in calendar:
            st.session_state[key] = pending_date

    current = st.session_state[key]

    previous_date = adjacent_date(
        navigation_dates,
        current,
        -1
    )

    next_date = adjacent_date(
        navigation_dates,
        current,
        1
    )

    if next_date is None:
        pause_playback()

    playing = st.session_state.get(
        "timeline_playing",
        False
    )

    c1, c2, c3, c4 = st.columns([1, 1, 3, 1])

    c1.button(
        "◀ Previous",
        disabled=previous_date is None,
        on_click=move_date,
        args=(key, navigation_dates, -1),
        use_container_width=True
    )

    if playing:
        c2.button(
            "⏸ Pause",
            on_click=pause_playback,
            use_container_width=True
        )
    else:
        c2.button(
            "▶ Play",
            disabled=next_date is None,
            on_click=start_playback,
            use_container_width=True
        )

    c3.markdown(
        f"<h3 style='text-align:center;margin:0'>"
        f"{current:%d %B %Y}</h3>",
        unsafe_allow_html=True
    )

    c4.button(
        "Next ▶",
        disabled=next_date is None,
        on_click=move_date,
        args=(key, navigation_dates, 1),
        use_container_width=True
    )

    if len(calendar) > 1:
        selected_date = st.select_slider(
            "Select date",
            options=calendar,
            format_func=lambda value: value.strftime(
                "%d %b %Y"
            ),
            key=key,
            on_change=pause_playback
        )
    else:
        selected_date = first_date

    daily = filtered.loc[
        filtered["date"].eq(selected_date)
    ]

    station_daily = daily.loc[
        daily["station_id"].eq(station_id)
    ]

    st.caption(
        f"Navigation dates: {len(navigation_dates)} | "
        f"Daily observations: {len(daily)} | "
        f"Selected station: {len(station_daily)} observations"
    )

    if not navigation_dates:
        st.info(
            "No acquisition dates satisfy the current filters."
        )

    if playing:
        st.caption(
            "Playback active. Only cached imagery is displayed."
        )

        playback_tick(
            key,
            navigation_dates,
            monotonic() + speed
        )

    return selected_date
