import React from "react";
import { ChatPanel, type ChatPanelProps } from "../../../components/chat";
import type { TableView } from "../../../../lib/types";
import Scoreboard, { type RowControls } from "./Scoreboard";
import styles from "./RightRail.module.css";

interface RightRailProps {
  table: TableView;
  clientId: string;
  chat: ChatPanelProps;
  rowControls?: RowControls;
  /** Under the scores: who deals next, the host's table size. */
  scoresFooter?: React.ReactNode;
}

/** Desktop right rail: scoreboard on top, chat filling the rest. */
export default function RightRail({
  table,
  clientId,
  chat,
  rowControls,
  scoresFooter,
}: RightRailProps) {
  return (
    <div className={styles.rail}>
      <div className={styles.scores}>
        <Scoreboard
          table={table}
          clientId={clientId}
          rowControls={rowControls}
          footer={scoresFooter}
        />
      </div>
      <div className={styles.chat}>
        <ChatPanel {...chat} />
      </div>
    </div>
  );
}
