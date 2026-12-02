import React from "react";
import { ChatPanel, type ChatPanelProps } from "../../../components/chat";
import type { TableView } from "../../../../lib/types";
import Scoreboard from "./Scoreboard";
import type { PlaceView } from "../../../../lib/places";
import styles from "./RightRail.module.css";

interface RightRailProps {
  table: TableView;
  clientId: string;
  chat: ChatPanelProps;
  placeControls?: (place: PlaceView) => React.ReactNode;
  /** Under the scores: who deals next, the host's table size. */
  scoresFooter?: React.ReactNode;
}

/** Desktop right rail: scoreboard on top, chat filling the rest. */
export default function RightRail({
  table,
  clientId,
  chat,
  placeControls,
  scoresFooter,
}: RightRailProps) {
  return (
    <div className={styles.rail}>
      <div className={styles.scores}>
        <Scoreboard
          table={table}
          clientId={clientId}
          placeControls={placeControls}
          footer={scoresFooter}
        />
      </div>
      <div className={styles.chat}>
        <ChatPanel {...chat} />
      </div>
    </div>
  );
}
