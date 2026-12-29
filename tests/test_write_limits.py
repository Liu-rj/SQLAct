import pytest

from sqlact.sql.compiler import CompileError
from sqlact.sql.write_limits import check_rewrite_keeps_write_limits

DRAFT = """INSERT INTO wishlist (page_url, product_name)
SELECT page_url, name FROM products
WHERE semantic_like(name, 'white computer desk')
LIMIT 1"""


@pytest.mark.parametrize(
    "rewritten",
    [
        # The LIMIT stays on the write's SELECT.
        "WITH m AS (SELECT page_url, name FROM products WHERE semantic_like(name, 'white computer desk'))"
        " INSERT INTO wishlist (page_url, product_name) SELECT page_url, name FROM m LIMIT 1",
        # The LIMIT moves into the CTE the write reads.
        "WITH m AS (SELECT page_url, name FROM products WHERE semantic_like(name, 'white computer desk') LIMIT 1)"
        " INSERT INTO wishlist (page_url, product_name) SELECT page_url, name FROM m",
        # The LIMIT moves onto the query that picks the key.
        "WITH k AS (SELECT page_url FROM products WHERE semantic_like(name, 'white computer desk') LIMIT 1)"
        " INSERT INTO wishlist (page_url, product_name)"
        " SELECT page_url, name FROM products WHERE page_url IN (SELECT page_url FROM k)",
        # A cross join of single-row CTEs.
        "WITH a AS (SELECT page_url FROM products LIMIT 1), b AS (SELECT name FROM products LIMIT 1)"
        " INSERT INTO wishlist (page_url, product_name) SELECT a.page_url, b.name FROM a CROSS JOIN b",
        # A source-level WITH.
        "INSERT INTO wishlist (page_url, product_name)"
        " WITH m AS (SELECT page_url, name FROM products LIMIT 1) SELECT page_url, name FROM m",
    ],
)
def test_rewrite_that_keeps_the_limit_is_accepted(rewritten):
    check_rewrite_keeps_write_limits([DRAFT], [rewritten])


@pytest.mark.parametrize(
    "rewritten",
    [
        # The SELECT moved into a CTE and its LIMIT 1 was dropped.
        "WITH m AS (SELECT page_url, name FROM products WHERE semantic_like(name, 'white computer desk'))"
        " INSERT INTO wishlist (page_url, product_name) SELECT page_url, name FROM m",
        "INSERT INTO wishlist (page_url, product_name) SELECT page_url, name FROM products LIMIT 3",
        # A bounded key CTE joined with an unbounded one.
        "WITH k AS (SELECT page_url FROM products LIMIT 1), m AS (SELECT page_url, name FROM products)"
        " INSERT INTO wishlist (page_url, product_name) SELECT m.page_url, m.name FROM m JOIN k ON k.page_url = m.page_url",
    ],
)
def test_rewrite_that_loosens_the_limit_is_rejected(rewritten):
    with pytest.raises(CompileError, match="loosened a row limit"):
        check_rewrite_keeps_write_limits([DRAFT], [rewritten])


def test_update_keeps_the_limit_on_its_key_query():
    draft = "UPDATE issues SET state = 'closed' WHERE page_url IN (SELECT page_url FROM issues ORDER BY id DESC LIMIT 1)"
    kept = (
        "WITH latest AS (SELECT page_url FROM issues ORDER BY id DESC LIMIT 1)"
        " UPDATE issues SET state = 'closed' WHERE page_url IN (SELECT page_url FROM latest)"
    )
    dropped = (
        "WITH latest AS (SELECT page_url FROM issues ORDER BY id DESC)"
        " UPDATE issues SET state = 'closed' WHERE page_url IN (SELECT page_url FROM latest)"
    )
    check_rewrite_keeps_write_limits([draft], [kept])
    with pytest.raises(CompileError, match="UPDATE on issues"):
        check_rewrite_keeps_write_limits([draft], [dropped])


@pytest.mark.parametrize(
    "draft",
    [
        # No LIMIT on the write: nothing to keep.
        "INSERT INTO wishlist (page_url, product_name) SELECT page_url, name FROM products",
        # A LIMIT that does not bound the write's input (a joined lookup).
        "INSERT INTO wishlist (page_url, product_name) SELECT p.page_url, p.name FROM products p"
        " JOIN (SELECT name FROM products LIMIT 1) n ON n.name = p.name",
    ],
)
def test_writes_without_a_bounding_limit_are_not_checked(draft):
    rewritten = "INSERT INTO wishlist (page_url, product_name) SELECT page_url, name FROM products"
    check_rewrite_keeps_write_limits([draft], [rewritten])


def test_two_limited_inserts_may_merge_within_their_total():
    drafts = [
        "INSERT INTO shopping_cart (page_url) SELECT page_url FROM products WHERE name = 'a' LIMIT 1",
        "INSERT INTO shopping_cart (page_url) SELECT page_url FROM products WHERE name = 'b' LIMIT 1",
    ]
    merged = (
        "INSERT INTO shopping_cart (page_url)"
        " (SELECT page_url FROM products WHERE name = 'a' LIMIT 1)"
        " UNION ALL (SELECT page_url FROM products WHERE name = 'b' LIMIT 1)"
    )
    check_rewrite_keeps_write_limits(drafts, [merged])


# A draft and a faithful rewrite of it. `forum_page_url = (SELECT ...)` picks one forum, not one post, so the draft
# takes up to 20 rows, and the check must not read the lookup as a limit of one row.
UPVOTE_DRAFT = """INSERT INTO post_votes (post_page_url, choice)
WITH top_twenty AS (
    SELECT p.post_page_url, p.comment_count
    FROM top_posts AS p
    WHERE p.forum_page_url = (
        SELECT forum_page_url
        FROM forums
        WHERE name = 'MechanicalKeyboards'
    )
    ORDER BY p.score DESC, p.post_id DESC
    LIMIT 20
)
SELECT post_page_url, 1
FROM top_twenty
WHERE comment_count > (SELECT AVG(comment_count) FROM top_twenty);"""

UPVOTE_REWRITE = """WITH target_forum AS MATERIALIZED (
    SELECT forum_page_url
    FROM forums
    WHERE name = 'MechanicalKeyboards'
),
top_twenty AS MATERIALIZED (
    SELECT post_page_url, comment_count
    FROM top_posts
    WHERE forum_page_url IN (
        SELECT forum_page_url FROM target_forum
    )
    ORDER BY score DESC, post_id DESC
    LIMIT 20
)
INSERT INTO post_votes (post_page_url, choice)
SELECT post_page_url, 1
FROM top_twenty
WHERE comment_count > (
    SELECT AVG(comment_count)
    FROM top_twenty
);"""


def test_scalar_key_lookup_does_not_bound_a_select_at_one_row():
    check_rewrite_keeps_write_limits([UPVOTE_DRAFT], [UPVOTE_REWRITE])


def test_upvote_rewrite_that_drops_the_top_twenty_limit_is_still_rejected():
    dropped = UPVOTE_REWRITE.replace("LIMIT 20\n", "")
    with pytest.raises(CompileError, match="takes at most 20 row"):
        check_rewrite_keeps_write_limits([UPVOTE_DRAFT], [dropped])


@pytest.mark.parametrize("operation", ["UPDATE issues SET state = 'closed'", "DELETE FROM issues"])
def test_update_and_delete_keep_their_scalar_key_bound(operation):
    draft = f"{operation} WHERE page_url IN (SELECT page_url FROM issues ORDER BY id DESC LIMIT 1)"
    kept = (
        "WITH latest AS (SELECT page_url FROM issues ORDER BY id DESC LIMIT 1)"
        f" {operation} WHERE page_url = (SELECT page_url FROM latest)"
    )
    check_rewrite_keeps_write_limits([draft], [kept])
