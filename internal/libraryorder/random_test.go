package libraryorder

import (
	"fmt"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
)

func TestRecentIDsBoundedAndValidated(t *testing.T) {
	req := httptest.NewRequest("GET", "/?recent_ids=1,2,2,0,-1,bad,3", nil)
	if got := RecentIDs(req); !reflect.DeepEqual(got, []int64{1, 2, 3}) {
		t.Fatalf("IDs = %v", got)
	}
	ids := make([]string, 201)
	for i := range ids {
		ids[i] = fmt.Sprint(i + 1)
	}
	req = httptest.NewRequest("GET", "/?recent_ids="+strings.Join(ids, ","), nil)
	if got := RecentIDs(req); len(got) != 200 || got[199] != 200 {
		t.Fatalf("unbounded IDs: %v", got)
	}
}

func TestMediaSaltsDoNotPairEqualIDs(t *testing.T) {
	for id := int64(1); id <= 200; id++ {
		if Rank(id, 7, ImageSalt) == Rank(id, 7, VideoSalt) {
			t.Fatalf("paired ID %d", id)
		}
	}
}
