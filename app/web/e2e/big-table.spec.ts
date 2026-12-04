import { expect, test, type APIRequestContext } from "@playwright/test";
import { createTable, joinInNewPage } from "./helpers";

// A table of seven: the host sets the size in the waiting room, six
// scripted players fill it, and five are dealt each hand while the dealer
// and the next to their right sit out. Mid-game the host makes room for an
// eighth, who joins at the dealer's right and starts from nothing. Nobody
// moves; the (2s, in e2e) turn clock plays the hands out.

const apiBase = "http://127.0.0.1:9100";

type Joined = { client_id: string; session_token: string };

async function joinWithSocket(
  request: APIRequestContext,
  tableId: string,
  name: string,
): Promise<WebSocket> {
  const res = await request.post(`${apiBase}/api/tables/${tableId}/join`, {
    data: { display_name: name },
  });
  expect(res.ok()).toBe(true);
  const joined = (await res.json()) as Joined;
  const ws = new WebSocket(`ws://127.0.0.1:9100/ws/table/${tableId}`, [
    `sheepshead.client.${joined.client_id}`,
    `sheepshead.token.${joined.session_token}`,
  ]);
  return new Promise((resolve, reject) => {
    ws.onopen = () => resolve(ws);
    ws.onerror = () => reject(new Error("scripted socket failed"));
  });
}

test("seven at the table, five dealt, and a late eighth joins", async ({
  page,
  request,
}) => {
  const tableId = await createTable(page, "Host", "e2e-big-table");
  await page.getByText("Advanced").click();
  const sizes = page.getByRole("group", { name: "Table size" });
  await sizes.getByRole("button", { name: "7" }).click();
  await expect(page.getByText("5 handed. 2 sit out each hand.")).toBeVisible();
  await expect(page.getByText("The table · 7 places")).toBeVisible();

  const sockets = [];
  for (let i = 1; i <= 6; i++) {
    sockets.push(await joinWithSocket(request, tableId, `Player ${i}`));
  }
  await expect(page.getByText("Open", { exact: true })).toHaveCount(0);

  await page.getByRole("button", { name: "Deal cards →" }).click();
  await page.waitForURL(/\/table\//);

  // The dealer and the one to their right sit the hand out.
  const rail = page.getByText(/^Running Scores/).locator("..");
  await expect(rail.getByText("Dealing", { exact: true })).toHaveCount(1);
  await expect(rail.getByText("Sitting out", { exact: true })).toHaveCount(1);
  // Whoever deals next sits the next hand out.
  await expect(rail.getByText(/^Next to deal/)).toBeVisible();

  // Room for one more, mid-game.
  await rail.getByRole("button", { name: "Change" }).click();
  await rail
    .getByRole("group", { name: "Table size" })
    .getByRole("button", { name: "8" })
    .click();
  await expect(rail.getByText("Table size 8")).toBeVisible();
  sockets.push(await joinWithSocket(request, tableId, "Late"));
  await expect(rail.getByText("Joining", { exact: true })).toBeVisible();

  const nextHand = page.getByRole("button", { name: "Next hand →" });
  await expect(nextHand).toBeVisible({ timeout: 100_000 });
  await nextHand.click();
  await expect(rail.getByText("Joining", { exact: true })).toHaveCount(0);

  // The late joiner's column shows they weren't there for hand 1.
  await page.getByRole("button", { name: "Scores" }).click();
  const lateColumn = page.getByRole("columnheader", { name: "Late" });
  await expect(lateColumn).toBeVisible();
  await expect(page.getByRole("cell", { name: "-", exact: true })).toHaveCount(
    1,
  );

  for (const ws of sockets) ws.close();
});

// On a phone the places past the fifth scroll in from the side, so the
// seats keep their height and the size picker stays under the thumb.
test("choosing a bigger table on a phone moves nothing", async ({
  browser,
}) => {
  const context = await browser.newContext({
    viewport: { width: 390, height: 664 },
    hasTouch: true,
    isMobile: true,
  });
  const page = await context.newPage();
  await createTable(page, "Host", "e2e-big-table-phone");
  await page.getByText("More options").click();
  const six = page
    .getByRole("group", { name: "Table size" })
    .getByRole("button", { name: "6" });
  await six.scrollIntoViewIfNeeded();
  const before = await six.boundingBox();

  await six.click();

  await expect(page.getByText("Places · 1/6")).toBeVisible();
  await expect(page.getByText("Open", { exact: true })).toHaveCount(1);
  expect(await six.boundingBox()).toEqual(before);

  // Back at five, the options stay open.
  await page
    .getByRole("group", { name: "Table size" })
    .getByRole("button", { name: "5" })
    .click();
  await expect(page.getByText("Seats", { exact: true })).toBeVisible();
  await expect(six).toBeVisible();
  await context.close();
});

// Trying is not an error: a guest is told calmly, and nothing is sent.
test("a guest choosing a table size is told it is the host's", async ({
  browser,
  page,
}) => {
  const tableId = await createTable(page, "Host", "e2e-big-table-guest");
  const guest = await joinInNewPage(browser, tableId, "Guest");
  // The seats on offer come with the word on who hosts.
  await expect(
    guest.getByRole("button", { name: "Take over" }).first(),
  ).toBeVisible();
  await guest.getByText("Advanced").click();
  await guest
    .getByRole("group", { name: "Table size" })
    .getByRole("button", { name: "6" })
    .click();
  await expect(
    guest.getByText("Only the host can change the table size."),
  ).toBeVisible();
  await expect(guest.getByText(/^Failed to update/)).toHaveCount(0);
});

// The host's phone sleeps while they send the link round, and someone goes
// back to the lobby: neither costs anyone their place.
test("coming and going in the waiting room of a bigger table", async ({
  browser,
  page,
  request,
}) => {
  const tableId = await createTable(page, "Host", "e2e-big-table-lobby");
  await page.getByText("Advanced").click();
  await page
    .getByRole("group", { name: "Table size" })
    .getByRole("button", { name: "6" })
    .click();
  await expect(page.getByText("The table · 6 places")).toBeVisible();
  const sockets = [];
  for (let i = 1; i <= 4; i++) {
    sockets.push(await joinWithSocket(request, tableId, `Player ${i}`));
  }
  const place = (name: string) =>
    page.getByRole("group", { name: /^Place \d$/ }).filter({ hasText: name });
  await expect(place("Player 4")).toHaveCount(1);

  const waitingRoom = page.url();
  await page.goto("about:blank");
  const guest = await joinInNewPage(browser, tableId, "Guest");
  await expect(guest.getByText("Away")).toBeVisible();
  await page.goto(waitingRoom);
  await expect(place("Host")).toHaveCount(1);
  await expect(place("Guest")).toHaveCount(1);

  await guest.getByText("Lobby ↗").click();
  await expect(place("Guest")).toHaveCount(0);
  await expect(page.getByText("Open", { exact: true })).toBeVisible();
  sockets.push(await joinWithSocket(request, tableId, "Late"));
  await expect(place("Late")).toHaveCount(1);

  await page.getByRole("button", { name: "Deal cards →" }).click();
  await page.waitForURL(/\/table\//);
  for (const ws of sockets) ws.close();
});
