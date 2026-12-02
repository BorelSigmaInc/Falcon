"use client";

import { useEffect, useState } from "react";

function useClock() {
  const [time, setTime] = useState("");
  useEffect(() => {
    const tick = () => {
      const now = new Date();
      setTime(
        `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`,
      );
    };
    tick();
    const id = window.setInterval(tick, 1000);
    return () => window.clearInterval(id);
  }, []);
  return time;
}

export function SiteHeader() {
  const time = useClock();

  return (
    <header className="site-header">
      <div className="topbar">
        <span className="label label-12 c-40">London</span>
        <span className="label label-12 c-40">New York</span>
        <span className="label label-12 c-40">Abu Dhabi</span>
        <span className="label label-12 c-black topbar-clock">{time}</span>
        <span className="label label-12 c-40 topbar-link">Falcon</span>
      </div>
      <div className="topbar-line" />
      <div className="brandbar">
        <a className="brandbar-mark" href="/">
          <img src="/brand/b-mark-black.svg" alt="Backett Howe" />
          <span className="brandbar-word label label-16 c-black">Backett Howe</span>
        </a>
        <div className="brandbar-actions">
          <span className="label label-12 c-40">Portfolio / Falcon</span>
        </div>
      </div>
      <div className="topbar-line" />
    </header>
  );
}
