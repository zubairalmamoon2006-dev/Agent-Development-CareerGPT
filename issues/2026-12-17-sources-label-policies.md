# Placement portal answers labelled "Policies"

- **Question:** "List all companies with placement roles in Bangalore this season."
- **What the agent showed:** a correct list from the placement portal, with "Sources used: Policies".
- **What was wrong:** only `search_placement_companies` was called; no policy was used.
- **Root cause:** `ChatArea.tsx` files every label it does not know under Policies, and the new
  "Placement portal" and "Internship portal" labels were missing from it.
- **Fix:** both portals have their own group and icon.
- **Files:** `frontend/src/app/components/ChatArea.tsx`
- **Commit:** `6c5e86d`
- **Verification:** frontend build passes; the label code was run on sample labels of all six kinds.
