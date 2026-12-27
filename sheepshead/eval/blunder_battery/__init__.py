"""The blunder battery: how often a policy makes a few known mistakes, read
on a frozen set of decisions so that checkpoints compare state for state.

A match score cannot see these mistakes: each moves the score by a few
thousandths per deal, below what a head-to-head read resolves. Each FAMILY
here names one kind of decision and splits it into cells: a WRONG cell,
where the named play loses and its probability should fall toward zero,
and a CONTROL cell, where the same play is right and its probability must
hold. Reading both tells a policy that learned the distinction from one
that just plays the named card less everywhere.

The pieces, in the order data flows through them:

- ``trick_context``: what one seat faces at a play decision.
- ``families``: the families and cells, each a rule over a trick context.
- ``node_set``: a driver checkpoint plays seeded deals; every decision a
  family names is frozen as a node.
- ``policy_read``: a probe checkpoint replays those deals and reports its
  probability of the named play at each node.
- ``value_read`` and ``prices``: both plays played out at the nodes, and what
  that makes each cell worth.
- ``call_preference``: which suit a picker calls, and whether the suit's
  name decides it.
- ``search_gain``: what the network's own search would gain at each bidding
  decision.
- ``battery``: all of it on any checkpoint, in one report.
- ``verdict``: two reads compared cell by cell, and each family's change in
  score.
"""
