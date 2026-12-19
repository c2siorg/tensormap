import axios from "./Axios";

// The list endpoints return at most 100 rows per request (default 50).
const PAGE_SIZE = 100;

/**
 * GETs a paginated list endpoint page by page and returns the first response with
 * `data.data` replaced by every row, so callers keep reading it as one list.
 * If any page fails, that page's response is returned instead.
 *
 * @param {string} url
 * @param {object} [params] - Extra query params (e.g. project_id).
 * @returns {Promise<import("axios").AxiosResponse>}
 */
export const fetchAllPages = async (url, params = {}) => {
  const first = await axios.get(url, { params: { ...params, offset: 0, limit: PAGE_SIZE } });
  const body = first.data;
  if (body?.success !== true || !Array.isArray(body.data)) return first;

  const rows = [...body.data];
  const total = body.pagination?.total ?? rows.length;
  while (rows.length < total) {
    const next = await axios.get(url, {
      params: { ...params, offset: rows.length, limit: PAGE_SIZE },
    });
    const page = next.data?.data;
    // A failed page fails the whole list: a partial list would look complete.
    if (next.data?.success !== true || !Array.isArray(page)) return next;
    // Rows deleted while paging leave the last pages empty.
    if (page.length === 0) break;
    rows.push(...page);
  }
  return { ...first, data: { ...body, data: rows } };
};
