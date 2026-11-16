// Package libraryorder defines the shared random order for library list APIs.
package libraryorder

import (
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"
)

const (
	MaxRecent       = 200
	mask      int64 = 2147483647
	ImageSalt int64 = 0x13579bdf
	VideoSalt int64 = 0x2468ace
)

// RecentIDs accepts at most 200 positive IDs. Invalid entries are ignored.
func RecentIDs(r *http.Request) []int64 {
	parts := strings.SplitN(r.URL.Query().Get("recent_ids"), ",", MaxRecent+1)
	ids := make([]int64, 0, min(len(parts), MaxRecent))
	for _, part := range parts[:min(len(parts), MaxRecent)] {
		if id, err := strconv.ParseInt(part, 10, 64); err == nil && id > 0 && !slices.Contains(ids, id) {
			ids = append(ids, id)
		}
	}
	return ids
}

// Rank matches the SQL expression in Clause and fits exactly in a JS number.
func Rank(id, seed, salt int64) int64 {
	x := ((id&mask)*1103515245 + ((seed + salt) & mask)) & mask
	return ((x|(x>>16))*1103515245 + 12345) & mask
}

// Clause sorts unseen before recent, then by rank and ID. column is an internal
// SQL identifier, never request input. All interpolated values are integers.
func Clause(column string, seed, salt int64, recent []int64) string {
	x := fmt.Sprintf("(((%s & 2147483647) * 1103515245 + %d) & 2147483647)", column, (seed+salt)&mask)
	rank := fmt.Sprintf("(((%s | (%s >> 16)) * 1103515245 + 12345) & 2147483647)", x, x)
	prefix := ""
	if len(recent) > 0 {
		ids := make([]string, len(recent))
		for i, id := range recent {
			ids[i] = strconv.FormatInt(id, 10)
		}
		prefix = fmt.Sprintf("%s IN (%s) ASC, ", column, strings.Join(ids, ","))
	}
	return prefix + rank + " ASC, " + column + " ASC"
}

func IsRecent(id int64, recent []int64) bool { return slices.Contains(recent, id) }
