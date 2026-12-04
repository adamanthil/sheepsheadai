import {
  expect,
  test,
  type APIRequestContext,
  type Browser,
  type Page,
} from "@playwright/test";
import { createTable } from "./helpers";
import type { TablePublic } from "../lib/types";
import { placeAtSeat, ownPlace } from "../lib/places";

// A client with no seat watches the public view, in line for a place. A seat
// dealt to a human who drops is held for them, with the AI covering. Four
// scripted humans and the host fill the table (each script holding a socket
// open so it reads as connected), and a sixth client joins.

const apiBase = "http://127.0.0.1:9100";

type Joined = { client_id: string; session_token: string };

async function joinViaApi(
  request: APIRequestContext,
  tableId: string,
  name: string,
): Promise<Joined> {
  const res = await request.post(`${apiBase}/api/tables/${tableId}/join`, {
    data: { display_name: name },
  });
  expect(res.ok()).toBe(true);
  return (await res.json()) as Joined;
}

function openSocket(tableId: string, joined: Joined): Promise<WebSocket> {
  const ws = new WebSocket(`ws://127.0.0.1:9100/ws/table/${tableId}`, [
    `sheepshead.client.${joined.client_id}`,
    `sheepshead.token.${joined.session_token}`,
  ]);
  return new Promise((resolve, reject) => {
    ws.onopen = () => resolve(ws);
    ws.onerror = () => reject(new Error("scripted socket failed"));
  });
}

/** Host a table, seat four scripted humans and join a sixth client, who
 * finds every seat taken and watches. */
async function fullTableWithWatcher(
  page: Page,
  request: APIRequestContext,
  tableName: string,
) {
  const tableId = await createTable(page, "Host", tableName);
  const humans = [];
  for (let i = 1; i <= 4; i++) {
    const joined = await joinViaApi(request, tableId, `Scripted ${i}`);
    humans.push({ joined, ws: await openSocket(tableId, joined) });
  }
  const watcher = await joinViaApi(request, tableId, "Watcher");
  return { tableId, humans, watcher };
}

async function openAsWatcher(
  browser: Browser,
  tableId: string,
  watcher: Joined,
): Promise<{ spectator: Page; close: () => Promise<void> }> {
  const context = await browser.newContext();
  const spectator = await context.newPage();
  await spectator.addInitScript(
    ([id, clientId, token]) => {
      window.localStorage.setItem(`sheepshead_client_id_${id}`, clientId);
      window.localStorage.setItem("sheepshead_session_token", token);
    },
    [tableId, watcher.client_id, watcher.session_token],
  );
  await spectator.goto(`/table/${tableId}`);
  await expect(spectator.getByText(/^Watching/)).toBeVisible();
  return { spectator, close: () => context.close() };
}

async function deal(page: Page) {
  await page.getByRole("button", { name: "Deal cards →" }).click();
  await page.waitForURL(/\/table\//);
}

test("a seat dealt to a human is not offered when they drop", async ({
  browser,
  page,
  request,
}) => {
  const { tableId, humans, watcher } = await fullTableWithWatcher(
    page,
    request,
    "e2e-spectate-held",
  );
  await deal(page);
  const { spectator, close } = await openAsWatcher(browser, tableId, watcher);
  await expect(spectator.getByText("In line for a seat")).toBeVisible();

  // After the (e2e) 5s grace an AI covers the seat, but keeps it for its
  // owner. (No chat notice to wait on: it is muted so soon after the join.)
  const publicTable = async () => {
    const res = await request.get(`${apiBase}/api/tables`);
    const tables = (await res.json()) as TablePublic[];
    return tables.find((t) => t.id === tableId)!;
  };
  const before = await publicTable();
  const seat = ownPlace(before, humans[0].joined.client_id)!.seat;
  humans[0].ws.close();
  await expect
    .poll(async () => placeAtSeat(await publicTable(), seat)?.isAI, {
      timeout: 30_000,
    })
    .toBe(true);
  // It plays under its own name: nobody sees the seat is held.
  const held = placeAtSeat(await publicTable(), seat)!;
  expect(held.name).not.toBe("Scripted 1");
  expect(held.ownerId).toBeNull();
  await expect(spectator.getByText("In line for a seat")).toBeVisible();
  await expect(
    spectator.getByRole("button", { name: /^Take seat/ }),
  ).toHaveCount(0);

  for (const h of humans.slice(1)) h.ws.close();
  await close();
});

test("someone in line gets the place a player leaves", async ({
  page,
  request,
}) => {
  const { tableId, humans, watcher } = await fullTableWithWatcher(
    page,
    request,
    "e2e-spectate-line",
  );
  const seat = (name: string) =>
    page.getByRole("group", { name: /^Seat \d$/ }).filter({ hasText: name });
  await expect(seat("Scripted 1")).toHaveCount(1);
  await expect(seat("Watcher")).toHaveCount(0);

  const left = await request.post(`${apiBase}/api/tables/${tableId}/leave`, {
    data: { client_id: humans[0].joined.client_id },
    headers: { Authorization: `Bearer ${humans[0].joined.session_token}` },
  });
  expect(left.ok()).toBe(true);

  await expect(seat("Scripted 1")).toHaveCount(0);
  await expect(seat("Watcher")).toHaveCount(1);
  const ws = await openSocket(tableId, watcher);
  for (const h of humans) h.ws.close();
  ws.close();
});
