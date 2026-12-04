import { useEffect, useState } from "react";

/** Something asked for once the hand ends (leaving, or closing the table).
 * It shows the moment it is chosen, ahead of the server's table_update; a
 * refusal puts the server's value back, with the reason shown. The choice
 * is dropped once the server agrees, so its later changes show as they
 * come. */
export function useAfterHandChoice(
  server: boolean,
  request: (on: boolean) => Promise<boolean>,
): [boolean, (on: boolean) => void] {
  const [choice, setChoice] = useState<boolean | null>(null);
  useEffect(() => {
    setChoice((c) => (c === server ? null : c));
  }, [server]);
  const choose = (on: boolean) => {
    setChoice(on);
    void request(on).then((ok) => {
      if (!ok) setChoice(null);
    });
  };
  return [choice ?? server, choose];
}
